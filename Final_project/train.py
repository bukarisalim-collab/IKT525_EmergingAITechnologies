# Section 2.1 - LoRA fine-tuning of Llama-3.2-1B on Alpaca
#
#   python train.py                 train with config.lora_rank
#   python train.py --rank 8        train with another rank
#   python train.py --all-ranks     train once for every rank in config.ranks_to_try
#   python train.py --check-data    sanity check of the split and token lengths, no training
import argparse
import json
import math
import shutil
import time
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler, set_seed

import config

device = "cuda"


# Data loading, splitting and preprocessing, also used by evaluate.py and inference.py
def load_alpaca():
    try:
        return load_dataset(config.dataset_id, split="train")
    except Exception as e:
        # fallback to the json file from canvas, put it in data/
        print(f"Could not load from HuggingFace ({e}), using local json")
        return load_dataset("json", data_files=str(config.data_dir / "alpaca_data_cleaned.json"), split="train")


def load_splits():
    # shuffle once with the fixed seed and cut out 10k / 2k / 2k,
    # so every script gets exactly the same split
    data = load_alpaca().shuffle(seed=config.seed)

    train = data.select(range(0, config.n_train))
    val = data.select(range(config.n_train, config.n_train + config.n_val))
    test = data.select(range(config.n_train + config.n_val, config.n_train + config.n_val + config.n_test))
    return train, val, test


def build_prompt(instruction, input_text=""):
    if input_text.strip():
        return config.prompt_with_input.format(instruction=instruction, input=input_text)
    return config.prompt_no_input.format(instruction=instruction)


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    # llama has no pad token, eos works fine since padded positions are masked anyway
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_example(example, tokenizer):
    prompt = build_prompt(example["instruction"], example["input"])

    # prompt and response are tokenized separately so the prompt tokens are
    # exactly the same as what the model sees at inference time
    prompt_ids = tokenizer(prompt)["input_ids"]  # adds <|begin_of_text|>
    response_ids = tokenizer(example["output"], add_special_tokens=False)["input_ids"]
    response_ids = response_ids + [tokenizer.eos_token_id]  # so the model learns when to stop

    input_ids = (prompt_ids + response_ids)[: config.max_length]
    # loss only on the response, prompt positions get -100 and are ignored
    labels = ([-100] * len(prompt_ids) + response_ids)[: config.max_length]

    return {"input_ids": input_ids, "labels": labels}


def tokenize_dataset(dataset, tokenizer):
    tokenized = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
    )
    # drop examples where truncation cut away the whole response (nothing to learn from)
    return tokenized.filter(lambda ex: any(label != -100 for label in ex["labels"]))


def collate_fn(batch, pad_token_id):
    # pad on the right to the longest sequence in the batch
    longest = max(len(ex["input_ids"]) for ex in batch)

    input_ids, labels, attention_mask = [], [], []
    for ex in batch:
        n_pad = longest - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_token_id] * n_pad)
        labels.append(ex["labels"] + [-100] * n_pad)
        attention_mask.append([1] * len(ex["input_ids"]) + [0] * n_pad)

    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_mask),
    }


def check_data():
    # quick sanity check: python train.py --check-data
    train, val, test = load_splits()
    print(f"train {len(train)}, val {len(val)}, test {len(test)}")

    tokenizer = load_tokenizer()
    print(build_prompt(train[0]["instruction"], train[0]["input"]) + train[0]["output"])

    tokenized = tokenize_dataset(train, tokenizer)
    lengths = sorted(len(ex["input_ids"]) for ex in tokenized)
    print(f"kept {len(tokenized)} of {len(train)} train examples")
    print(f"token lengths: median {lengths[len(lengths) // 2]}, 99th pct {lengths[int(len(lengths) * 0.99)]}, max {lengths[-1]}")

    batch = collate_fn([tokenized[0], tokenized[1]], tokenizer.pad_token_id)
    print({k: v.shape for k, v in batch.items()})


@torch.no_grad()
def validation_loss(model, loader):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=config.use_fp16):
            loss = model(**batch).loss

        # the loss is a mean over the response tokens in this batch, turn it back
        # into a sum so the final number is a mean over all val tokens
        # (labels are shifted by one inside the model, hence the [:, 1:])
        n_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    model.train()
    return total_loss / total_tokens


def train(rank):
    run_dir = config.runs_dir / f"rank_{rank}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lora_alpha = config.lora_alpha_ratio * rank

    # set seed
    set_seed(config.seed)

    # load alpaca-cleaned from HF (json in data/ only as fallback)
    # shuffle + split 10k / 2k / 2k
    # format prompts, tokenize, mask prompt tokens in labels so loss is only on the response
    tokenizer = load_tokenizer()
    train_data, val_data, _ = load_splits()
    train_data = tokenize_dataset(train_data, tokenizer)
    val_data = tokenize_dataset(val_data, tokenizer)

    collate = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(val_data, batch_size=config.batch_size, collate_fn=collate)

    # reset here so the peak memory includes the model itself
    torch.cuda.reset_peak_memory_stats()

    # load base model + tokenizer (pad token = eos)
    # base weights stay in fp32, fp16 is only used through autocast (V100 has no bf16)
    model = AutoModelForCausalLM.from_pretrained(config.model_id, dtype=torch.float32).to(device)
    model.config.use_cache = False  # only needed for generation

    # add LoRA adapters, print trainable params
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    print(f"rank {rank}: {trainable_params:,} trainable of {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum_steps)
    total_steps = steps_per_epoch * config.epochs
    scheduler = get_scheduler(
        config.lr_scheduler,
        optimizer,
        num_warmup_steps=int(config.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    # scales the loss up so small fp16 gradients don't round to zero
    scaler = torch.amp.GradScaler("cuda", enabled=config.use_fp16)

    # train 3 epochs, log train + val loss
    history = {"steps_per_epoch": steps_per_epoch, "train": [], "val": []}
    best_val_loss, best_step = float("inf"), 0
    step = 0

    # val loss before any training, gives the starting point of the curve
    history["val"].append({"step": 0, "loss": validation_loss(model, val_loader)})
    print(f"val loss before training: {history['val'][0]['loss']:.4f}")

    # track training time and peak GPU memory
    start_time = time.perf_counter()
    model.train()

    for epoch in range(config.epochs):
        progress = tqdm(train_loader, desc=f"rank {rank} | epoch {epoch + 1}/{config.epochs}")
        step_loss = 0.0

        for i, batch in enumerate(progress):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=config.use_fp16):
                loss = model(**batch).loss / config.grad_accum_steps
            scaler.scale(loss).backward()
            step_loss += loss.item()

            # gradient accumulation: only update every grad_accum_steps batches
            if (i + 1) % config.grad_accum_steps != 0 and i + 1 != len(train_loader):
                continue

            scaler.unscale_(optimizer)  # so clipping sees the real gradient values
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

            step += 1
            history["train"].append({"step": step, "loss": step_loss, "lr": scheduler.get_last_lr()[0]})
            progress.set_postfix(loss=f"{step_loss:.3f}")
            step_loss = 0.0

            if step % config.eval_steps == 0 or step == total_steps:
                val_loss = validation_loss(model, val_loader)
                history["val"].append({"step": step, "loss": val_loss})
                progress.write(f"step {step}: val loss {val_loss:.4f}")

                # save best checkpoint on val loss -> outputs/best_model.pt
                # only the LoRA weights are saved, not the 1B base model
                if val_loss < best_val_loss:
                    best_val_loss, best_step = val_loss, step
                    torch.save(
                        {
                            "rank": rank,
                            "lora_alpha": lora_alpha,
                            "lora_dropout": config.lora_dropout,
                            "target_modules": config.target_modules,
                            "step": step,
                            "val_loss": val_loss,
                            "adapter": get_peft_model_state_dict(model),
                        },
                        run_dir / "best_model.pt",
                    )

    training_time = time.perf_counter() - start_time
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    results = {
        "rank": rank,
        "lora_alpha": lora_alpha,
        "seed": config.seed,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": 100 * trainable_params / total_params,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "total_steps": total_steps,
        "training_time_min": training_time / 60,  # includes the validation passes
        "peak_gpu_memory_gb": peak_memory,
    }
    print(json.dumps(results, indent=2))

    # save loss history for plotting -> outputs/plots/loss_curves.png
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # only the chosen rank ends up as the submitted checkpoint
    if rank == config.lora_rank:
        shutil.copy(run_dir / "best_model.pt", config.best_model_path)
        print(f"copied rank {rank} checkpoint to {config.best_model_path}")

    del model, optimizer, scaler
    torch.cuda.empty_cache()


def smooth(values, window=20):
    # the per-step train loss is noisy, a moving average makes the trend readable
    if len(values) < window:
        return np.array(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_loss_curves():
    run_dirs = sorted(config.runs_dir.glob("rank_*"), key=lambda p: int(p.name.split("_")[1]))
    if not run_dirs:
        return
    config.plots_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for run_dir in run_dirs:
        with open(run_dir / "history.json") as f:
            history = json.load(f)
        label = run_dir.name.replace("rank_", "r = ")

        train_loss = smooth([h["loss"] for h in history["train"]])
        train_steps = [h["step"] for h in history["train"]][len(history["train"]) - len(train_loss):]
        ax_train.plot(train_steps, train_loss, label=label)

        ax_val.plot([h["step"] for h in history["val"]], [h["loss"] for h in history["val"]], marker="o", markersize=3, label=label)

    # dashed lines at the epoch boundaries
    for epoch in range(1, config.epochs):
        for ax in (ax_train, ax_val):
            ax.axvline(epoch * history["steps_per_epoch"], color="grey", linestyle="--", linewidth=0.8)

    ax_train.set_title("Training loss (moving average, 20 steps)")
    ax_val.set_title("Validation loss")
    for ax in (ax_train, ax_val):
        ax.set_xlabel("Optimizer step")
        ax.grid(alpha=0.3)
        ax.legend()
    ax_train.set_ylabel("Cross-entropy loss (response tokens)")

    fig.tight_layout()
    fig.savefig(config.plots_dir / "loss_curves.png", dpi=150)
    plt.close(fig)
    print(f"saved {config.plots_dir / 'loss_curves.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of Llama-3.2-1B on Alpaca")
    parser.add_argument("--rank", type=int, default=config.lora_rank)
    parser.add_argument("--all-ranks", action="store_true", help="train once for every rank in config.ranks_to_try")
    parser.add_argument("--check-data", action="store_true", help="sanity check the split and token lengths, no training")
    args = parser.parse_args()

    if args.check_data:
        check_data()
    else:
        # repeat for the different ranks
        ranks = config.ranks_to_try if args.all_ranks else [args.rank]
        for rank in ranks:
            train(rank)

        plot_loss_curves()
