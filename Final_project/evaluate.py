# Section 2.2 - base model vs fine-tuned model on the test set
#
#   python evaluate.py --check-metrics  sanity check F1 and perplexity on a few cases
#   python evaluate.py --rank-ppl     test perplexity for the base model and every rank (rank analysis)
#   python evaluate.py                10 samples: generate, perplexity, F1, blind scoring sheet
#   python evaluate.py --add-scores   read the manual scores back in and compute mean + std
#   python evaluate.py --gen-ppl      perplexity of each model's own saved output (no new generation)
import argparse
import json
import random
import re
import string
from collections import Counter
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import set_seed

import config
from inference import device, generate, load_model
from train import collate_fn, load_splits, load_tokenizer, tokenize_dataset, tokenize_example, validation_loss

eval_path = config.generations_dir / "test_set_evaluation.json"
scoring_dir = config.generations_dir / "blind_scoring"

# keyword rules to get one test example per instruction type, checked in this order
categories = {
    "coding": r"\b(code|python|java|javascript|sql|html|function|program|algorithm)\b",
    "math": r"\b(calculate|compute|solve|equation|sum of|how many|convert)\b",
    "translation": r"\btranslat",
    "summarization": r"\bsummar",
    "creative writing": r"\b(poem|story|haiku|song|slogan|tweet)\b",
    "rewriting": r"\b(rewrite|rephrase|paraphrase|edit|correct the)\b",
    "classification": r"\b(classify|categorize|categorise|sentiment|which category)\b",
    "brainstorming / lists": r"^(list|name|give|generate|suggest|brainstorm)\b",
    "explanation": r"^(explain|describe|why)\b",
    "open question": r"^(what|who|when|where|how)\b",
}

# the keyword rules got some labels wrong, these were corrected after reading the picked examples
relabel = {
    160: "algorithm description",  # "write an algorithm", asks for steps and not code
    13: "word creation",  # "generate an original word ..."
}
# test_0011 (largest prime factor of 5! + 6!) is math, not an open question,
# so it is swapped for a real open question from the test set
replace = {11: 96}


# token-level F1 (bag of tokens, lowercase, strip punctuation)
def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return text.split()


def token_f1(prediction, reference):
    pred_tokens, ref_tokens = normalize(prediction), normalize(reference)
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    # Counter & Counter keeps the minimum count, so repeated words are only matched as often as they occur in both
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


# perplexity on response tokens only
# the prompt is masked with -100 (same as training), so this is the perplexity
# of the reference response given the prompt
@torch.no_grad()
def example_perplexity(model, tokenizer, example):
    tokens = tokenize_example(example, tokenizer)
    input_ids = torch.tensor([tokens["input_ids"]], device=device)
    labels = torch.tensor([tokens["labels"]], device=device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=config.use_fp16):
        loss = model(input_ids=input_ids, labels=labels).loss
    return float(torch.exp(loss))


# perplexity of the model's own saved output (cut at ###) given the same prompt, prompt masked as above.
# eos is only kept when the model stopped by itself: not cut at ### and shorter than max_new_tokens
@torch.no_grad()
def generated_perplexity(model, tokenizer, example, model_output):
    generated = {"instruction": example["instruction"], "input": example["input"], "output": model_output["output"]}
    tokens = tokenize_example(generated, tokenizer)  # this always adds eos at the end

    raw_length = len(tokenizer(model_output["raw_output"], add_special_tokens=False)["input_ids"])
    stopped = model_output["output"] == model_output["raw_output"] and raw_length < config.max_new_tokens
    if not stopped:
        tokens = {k: v[:-1] for k, v in tokens.items()}

    input_ids = torch.tensor([tokens["input_ids"]], device=device)
    labels = torch.tensor([tokens["labels"]], device=device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=config.use_fp16):
        loss = model(input_ids=input_ids, labels=labels).loss
    return float(torch.exp(loss))


def insert_after(d, after, key, value):
    # keeps the json readable: the new field goes next to the one it belongs with
    new = {}
    for k, v in d.items():
        if k == key:
            continue
        new[k] = v
        if k == after:
            new[key] = value
    return new


def generated_perplexities():
    # uses the saved 2.2 outputs, nothing is generated again
    with open(eval_path) as f:
        results = json.load(f)
    tokenizer = load_tokenizer()

    for name, adapter_path in (("base_model", None), ("fine_tuned_model", config.best_model_path)):
        model = load_model(adapter_path)
        for example in results["examples"]:
            ppl = generated_perplexity(model, tokenizer, example, example[name])
            example[name] = insert_after(example[name], "perplexity", "generated_perplexity", ppl)
            print(f"  {example['example_id']} {name}: generated perplexity {ppl:.3f}")
        del model
        torch.cuda.empty_cache()

    results["metrics"] = insert_after(
        results["metrics"],
        "perplexity",
        "generated_perplexity",
        "exp of the mean negative log-likelihood of the model's own output (cut at '###') given the prompt, prompt tokens "
        "excluded; end-of-sequence token included only if the model stopped by itself",
    )
    results["summary"] = summarize(results["examples"])
    save_json(results, eval_path)
    print(json.dumps(results["summary"], indent=2))


# test metrics on a couple of samples first
def check_metrics():
    # small cases that can be worked out by hand
    assert token_f1("The cat sat.", "the cat sat") == 1.0  # case and punctuation are ignored
    assert token_f1("dog", "the cat sat") == 0.0
    # 2 of 4 predicted words match, 2 of 3 reference words: P = 0.5, R = 0.667, F1 = 0.571
    assert abs(token_f1("the cat ran away", "the cat sat") - 4 / 7) < 1e-9
    # "the" twice in the prediction but once in the reference only counts once: P = 2/3, R = 1, F1 = 0.8
    assert abs(token_f1("the the cat", "the cat") - 0.8) < 1e-9
    print("F1 checks passed")

    # perplexity: a response the model is given should be far less surprising than a random one
    tokenizer = load_tokenizer()
    _, _, test = load_splits()
    model = load_model()
    real = test[0]
    shuffled = dict(real, output=" ".join(random.Random(0).sample(real["output"].split(), len(real["output"].split()))))
    print(f"perplexity of the real reference:     {example_perplexity(model, tokenizer, real):.2f}")
    print(f"perplexity of the same words shuffled: {example_perplexity(model, tokenizer, shuffled):.2f}")


def test_set_perplexity(model, test_loader):
    # mean loss over every response token in the 2000 test examples, then exp
    return float(np.exp(validation_loss(model, test_loader)))


# pick 10 diverse test samples (qa, summary, rewrite, code, math, creative...)
def pick_samples(test):
    picked = {}
    for idx, example in enumerate(test):
        # skip very long references, the model can only write max_new_tokens
        if len(example["output"].split()) > 150:
            continue
        instruction = example["instruction"].lower()
        for category, pattern in categories.items():
            if re.search(pattern, instruction):
                if category not in picked:
                    picked[category] = idx
                break
        if len(picked) == len(categories):
            break
    samples = []
    for category in categories:
        if category in picked:
            idx = replace.get(picked[category], picked[category])
            samples.append((relabel.get(idx, category), idx))
    return samples


def mean_std(values):
    # sample standard deviation (ddof=1), we only have 10 examples
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def rank_perplexities():
    set_seed(config.seed)
    tokenizer = load_tokenizer()
    _, _, test = load_splits()
    test_loader = DataLoader(
        tokenize_dataset(test, tokenizer),
        batch_size=config.batch_size,
        collate_fn=partial(collate_fn, pad_token_id=tokenizer.pad_token_id),
    )

    results = {"n_test_examples": len(test)}
    model = load_model()
    results["base_model"] = test_set_perplexity(model, test_loader)
    print(f"base model: test perplexity {results['base_model']:.3f}")
    del model

    for rank in config.ranks_to_try:
        model = load_model(config.runs_dir / f"rank_{rank}" / "best_model.pt")
        results[f"rank_{rank}"] = test_set_perplexity(model, test_loader)
        print(f"rank {rank}: test perplexity {results[f'rank_{rank}']:.3f}")
        del model
        torch.cuda.empty_cache()

    with open(config.runs_dir / "test_perplexity.json", "w") as f:
        json.dump(results, f, indent=2)
    write_rank_summary()


def write_rank_summary():
    # one file with everything the rank analysis needs, rank_runs/ itself is not submitted
    with open(config.runs_dir / "test_perplexity.json") as f:
        test_ppl = json.load(f)

    runs = []
    for rank in config.ranks_to_try:
        with open(config.runs_dir / f"rank_{rank}" / "results.json") as f:
            results = json.load(f)
        with open(config.runs_dir / f"rank_{rank}" / "history.json") as f:
            history = json.load(f)
        results["final_val_loss"] = history["val"][-1]["loss"]
        results["test_perplexity"] = test_ppl[f"rank_{rank}"]
        runs.append(results)

    summary = {
        "chosen_rank": config.lora_rank,
        "note": "ranks 4, 8, 16, 32 were planned up front; rank 2 was added afterwards because the lowest rank (4) came out best",
        "base_model": {"val_loss": history["val"][0]["loss"], "test_perplexity": test_ppl["base_model"]},
        "runs": runs,
    }
    save_json(summary, config.output_dir / "rank_analysis.json")
    print(f"saved {config.output_dir / 'rank_analysis.json'}")


def run_evaluation():
    # rebuild the same test split (same seed)
    set_seed(config.seed)
    tokenizer = load_tokenizer()
    _, _, test = load_splits()
    samples = pick_samples(test)

    test_loader = DataLoader(
        tokenize_dataset(test, tokenizer),
        batch_size=config.batch_size,
        collate_fn=partial(collate_fn, pad_token_id=tokenizer.pad_token_id),
    )

    checkpoint = torch.load(config.best_model_path, map_location="cpu", weights_only=True)
    models = {
        "base_model": None,
        "fine_tuned_model": config.best_model_path,
    }

    examples = [
        {
            "example_id": f"test_{idx:04d}",
            "category": category,
            "instruction": test[idx]["instruction"],
            "input": test[idx]["input"],
            "reference_output": test[idx]["output"],
        }
        for category, idx in samples
    ]
    full_test_ppl = {}

    # load base model and base + LoRA adapter
    # generate outputs from both models
    for name, adapter_path in models.items():
        model = load_model(adapter_path)
        full_test_ppl[name] = test_set_perplexity(model, test_loader)
        print(f"{name}: perplexity on the full test set {full_test_ppl[name]:.3f}")

        # score: ppl, f1, manual 1-5 rubric score (manual is filled in later, blind)
        for example, (_, idx) in zip(examples, samples):
            output, raw_output = generate(
                model, tokenizer, example["instruction"], example["input"], strategy="greedy", return_raw=True
            )
            example[name] = {
                "output": output,
                "perplexity": example_perplexity(model, tokenizer, test[idx]),
                "f1": token_f1(output, example["reference_output"]),
                "manual_score": None,
                # before the "###" cut, kept to show how much the base model runs on
                "raw_output": raw_output,
                "f1_raw": token_f1(raw_output, example["reference_output"]),
            }
            print(f"  {example['example_id']} ({example['category']}): f1 {example[name]['f1']:.3f}")

        del model
        torch.cuda.empty_cache()

    results = {
        "description": "Section 2.2: base Llama-3.2-1B vs LoRA fine-tuned model on 10 held-out test examples",
        "seed": config.seed,
        "fine_tuned_checkpoint": {
            "path": "outputs/best_model.pt",
            "lora_rank": checkpoint["rank"],
            "lora_alpha": checkpoint["lora_alpha"],
            "best_step": checkpoint["step"],
            "val_loss": checkpoint["val_loss"],
        },
        "generation": {
            "strategy": "greedy",
            "max_new_tokens": config.max_new_tokens,
            "post_processing": "output cut at the first '###' (start of a new prompt-template section), applied to both models; "
            "the uncut text is kept as raw_output / f1_raw",
        },
        "sample_selection": "one test example per instruction type found with keyword rules, then checked by hand: "
        "test_0160 and test_0013 relabelled, test_0011 (math) replaced by test_0096 (open question)",
        "metrics": {
            "perplexity": "exp of the mean negative log-likelihood of the reference response tokens given the prompt (prompt tokens excluded)",
            "f1": "bag-of-words overlap between generated output and reference, lowercased, punctuation removed",
            "manual_score": "1-5 rubric from the handout, scored blind (outputs shuffled, model hidden)",
        },
        "full_test_set_perplexity": {"n_examples": len(test), **full_test_ppl},
        "summary": None,
        "examples": examples,
    }
    results["summary"] = summarize(examples)

    # save -> outputs/generations/test_set_evaluation.json
    save_json(results, eval_path)
    make_scoring_sheet(examples)


def make_scoring_sheet(examples):
    # every output gets its own anonymous item, shuffled so the model cannot be guessed from the order
    items = []
    for example in examples:
        for name in ("base_model", "fine_tuned_model"):
            items.append((example, name))
    random.Random(config.seed).shuffle(items)

    sheet, key = [], {}
    for i, (example, name) in enumerate(items, start=1):
        item_id = f"item_{i:02d}"
        key[item_id] = {"example_id": example["example_id"], "model": name}
        sheet.append(
            {
                "item_id": item_id,
                "instruction": example["instruction"],
                "input": example["input"],
                "reference_output": example["reference_output"],
                "response": example[name]["output"],
                "score": None,
            }
        )

    scoring_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "rubric": {
                "5": "Perfect: fully correct answer, clear explanation, perfect instruction following",
                "4": "Good: correct answer with minor issues in clarity or completeness",
                "3": "Acceptable: partially correct, misses some aspects or has minor errors",
                "2": "Poor: major misunderstandings but attempted the task",
                "1": "Fail: completely wrong or failed to follow instruction",
            },
            "items": sheet,
        },
        scoring_dir / "scoring_sheet.json",
    )
    # don't open this one before all items are scored
    save_json(key, scoring_dir / "key.json")
    print(f"fill in the scores in {scoring_dir / 'scoring_sheet.json'}, then run: python evaluate.py --add-scores")


def add_scores():
    with open(eval_path) as f:
        results = json.load(f)
    with open(scoring_dir / "scoring_sheet.json") as f:
        sheet = json.load(f)["items"]
    with open(scoring_dir / "key.json") as f:
        key = json.load(f)

    examples = {ex["example_id"]: ex for ex in results["examples"]}
    for item in sheet:
        score = item["score"]
        assert score in (1, 2, 3, 4, 5), f"{item['item_id']} has no valid score (got {score})"
        match = key[item["item_id"]]
        examples[match["example_id"]][match["model"]]["manual_score"] = score

    results["summary"] = summarize(results["examples"])
    save_json(results, eval_path)
    print(json.dumps(results["summary"], indent=2))


# mean + std for each metric
def summarize(examples):
    summary = {}
    for name in ("base_model", "fine_tuned_model"):
        summary[name] = {
            "perplexity": mean_std([ex[name]["perplexity"] for ex in examples]),
            "f1": mean_std([ex[name]["f1"] for ex in examples]),
            "f1_raw": mean_std([ex[name]["f1_raw"] for ex in examples]),
        }
        if all("generated_perplexity" in ex[name] for ex in examples):
            summary[name]["generated_perplexity"] = mean_std([ex[name]["generated_perplexity"] for ex in examples])
        scores = [ex[name]["manual_score"] for ex in examples]
        if all(s is not None for s in scores):
            summary[name]["manual_score"] = mean_std(scores)
    return summary


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA fine-tuned Llama-3.2-1B on the test set")
    parser.add_argument("--rank-ppl", action="store_true", help="test perplexity for the base model and every rank")
    parser.add_argument("--add-scores", action="store_true", help="merge the blind manual scores into the results")
    parser.add_argument("--check-metrics", action="store_true", help="sanity check F1 and perplexity on a few cases")
    parser.add_argument("--gen-ppl", action="store_true", help="perplexity of each model's own saved 2.2 output")
    args = parser.parse_args()

    if args.check_metrics:
        check_metrics()
    elif args.gen_ppl:
        generated_perplexities()
    elif args.rank_ppl:
        rank_perplexities()
    elif args.add_scores:
        add_scores()
    else:
        run_evaluation()
