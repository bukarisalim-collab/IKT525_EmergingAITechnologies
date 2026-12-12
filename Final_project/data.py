# Data loading, splitting and preprocessing, shared by train / evaluate / inference
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

import config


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


if __name__ == "__main__":
    # quick sanity check: python data.py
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
