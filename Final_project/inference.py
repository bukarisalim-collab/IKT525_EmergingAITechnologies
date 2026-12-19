# Generate responses + Section 2.3 sampling comparison
#
#   python inference.py --instruction "..." [--input "..."] [--strategy top_p_0.9] [--base]
#   python inference.py                 run the 10 prompts in ood_prompts.json with all 3 strategies
#   python inference.py --add-scores    read the manual scores back in and summarize per strategy
import argparse
import json
import random

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, set_seed

import config
from train import build_prompt, load_tokenizer

device = "cuda"
prompts_path = config.project_dir / "ood_prompts.json"
comparison_path = config.generations_dir / "sampling_comparison.json"
scoring_dir = config.generations_dir / "blind_scoring_sampling"

rubric = {
    "5": "Perfect: fully correct answer, clear explanation, perfect instruction following",
    "4": "Good: correct answer with minor issues in clarity or completeness",
    "3": "Acceptable: partially correct, misses some aspects or has minor errors",
    "2": "Poor: major misunderstandings but attempted the task",
    "1": "Fail: completely wrong or failed to follow instruction",
}
# common failure modes from the project help guide (section 8)
failure_types = ["instruction misunderstanding", "incomplete response", "hallucination", "repetition", "off-topic"]

# the three strategies for 2.3, greedy is also used for the 2.2 evaluation.
# llama's own generation_config has do_sample=True, temperature=0.6, top_p=0.9,
# so every setting is given explicitly here to override it.
# top_k is switched off (0) for the sampled strategies, otherwise the default top_k=50 is applied as well
sampling_strategies = {
    "greedy": {"do_sample": False, "temperature": None, "top_p": None},
    "temperature_0.7": {"do_sample": True, "temperature": config.temperature, "top_p": 1.0, "top_k": 0},
    "top_p_0.9": {"do_sample": True, "temperature": 1.0, "top_p": config.top_p, "top_k": 0},
}


# load base model + LoRA adapter from outputs/best_model.pt
def load_model(adapter_path=None):
    model = AutoModelForCausalLM.from_pretrained(config.model_id, dtype=torch.float32).to(device)

    if adapter_path is not None:
        checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=True)
        lora_config = LoraConfig(
            r=checkpoint["rank"],
            lora_alpha=checkpoint["lora_alpha"],
            lora_dropout=checkpoint["lora_dropout"],
            target_modules=checkpoint["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        result = set_peft_model_state_dict(model, checkpoint["adapter"])
        assert not result.unexpected_keys, f"adapter does not match the model: {result.unexpected_keys[:3]}"

    model.eval()
    return model


# generate function (format prompt, return only the response part)
@torch.no_grad()
def generate(model, tokenizer, instruction, input_text="", strategy="greedy", return_raw=False):
    prompt = build_prompt(instruction, input_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.autocast("cuda", dtype=torch.float16, enabled=config.use_fp16):
        output_ids = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **sampling_strategies[strategy],
        )

    # the output contains the prompt as well, cut it off
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # "###" starts a new section of the prompt template, so anything after it is the
    # model inventing the next example (mostly the base model, which never learned to stop)
    cut = response.split("###")[0].strip()
    if return_raw:
        return cut, response.strip()
    return cut


def run_sampling_comparison():
    tokenizer = load_tokenizer()
    model = load_model(config.best_model_path)

    # 10 new prompts NOT from alpaca (question, creative, reasoning, coding, ...)
    with open(prompts_path) as f:
        prompts = json.load(f)

    # run each prompt with:
    #     greedy
    #     temperature = 0.7
    #     top_p = 0.9
    examples = []
    for prompt in prompts:
        example = dict(prompt, outputs={})
        for strategy in sampling_strategies:
            # same seed before every generation, so each sampled output can be reproduced on its own
            set_seed(config.seed)
            output = generate(model, tokenizer, prompt["instruction"], prompt["input"], strategy)
            example["outputs"][strategy] = {"output": output, "manual_score": None, "failure_types": [], "notes": ""}
            print(f"{prompt['example_id']} [{strategy}]: {output[:80]!r}")
        examples.append(example)

    checkpoint = torch.load(config.best_model_path, map_location="cpu", weights_only=True)
    results = {
        "description": "Section 2.3: sampling strategies on 10 new instructions from outside Alpaca, LoRA fine-tuned model",
        "model": f"{config.model_id} + LoRA (rank {checkpoint['rank']}, outputs/best_model.pt)",
        "seed": config.seed,
        "max_new_tokens": config.max_new_tokens,
        "strategies": {name: {k: v for k, v in params.items() if v is not None} for name, params in sampling_strategies.items()},
        "failure_types": failure_types,
        "summary": None,
        "examples": examples,
    }

    # save -> outputs/generations/sampling_comparison.json
    save_json(results, comparison_path)
    make_scoring_sheet(examples)


# manual 1-5 score + note what went wrong
def make_scoring_sheet(examples):
    # all 30 outputs shuffled with anonymous ids, so the strategy is hidden while scoring
    items = [(example, strategy) for example in examples for strategy in sampling_strategies]
    random.Random(config.seed).shuffle(items)

    sheet, key = [], {}
    for i, (example, strategy) in enumerate(items, start=1):
        item_id = f"item_{i:02d}"
        key[item_id] = {"example_id": example["example_id"], "strategy": strategy}
        sheet.append(
            {
                "item_id": item_id,
                "instruction": example["instruction"],
                "input": example["input"],
                "good_answer": example["good_answer"],
                "response": example["outputs"][strategy]["output"],
                "score": None,
                "failure_types": [],
                "notes": "",
            }
        )

    save_json({"rubric": rubric, "failure_types": failure_types, "items": sheet}, scoring_dir / "scoring_sheet.json")
    # don't open this one before all items are scored
    save_json(key, scoring_dir / "key.json")
    print(f"fill in the scores in {scoring_dir / 'scoring_sheet.json'}, then run: python inference.py --add-scores")


def add_scores():
    with open(comparison_path) as f:
        results = json.load(f)
    with open(scoring_dir / "scoring_sheet.json") as f:
        sheet = json.load(f)["items"]
    with open(scoring_dir / "key.json") as f:
        key = json.load(f)

    examples = {ex["example_id"]: ex for ex in results["examples"]}
    for item in sheet:
        assert item["score"] in (1, 2, 3, 4, 5), f"{item['item_id']} has no valid score (got {item['score']})"
        unknown = set(item["failure_types"]) - set(failure_types)
        assert not unknown, f"{item['item_id']} has unknown failure types: {unknown}"

        match = key[item["item_id"]]
        examples[match["example_id"]]["outputs"][match["strategy"]].update(
            manual_score=item["score"], failure_types=item["failure_types"], notes=item["notes"]
        )

    # mean + std of the score and how often each failure type shows up, per strategy
    summary = {}
    for strategy in sampling_strategies:
        outputs = [ex["outputs"][strategy] for ex in results["examples"]]
        scores = [out["manual_score"] for out in outputs]
        summary[strategy] = {
            "manual_score": {"mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1))},
            "failure_counts": {ft: sum(ft in out["failure_types"] for out in outputs) for ft in failure_types},
        }
    results["summary"] = summary
    save_json(results, comparison_path)
    print(json.dumps(summary, indent=2))


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate responses with the fine-tuned model / run the 2.3 sampling comparison")
    parser.add_argument("--instruction", help="generate a response to a single instruction")
    parser.add_argument("--input", default="", help="optional input for --instruction")
    parser.add_argument("--strategy", default="greedy", choices=sampling_strategies)
    parser.add_argument("--base", action="store_true", help="use the base model without the LoRA adapter")
    parser.add_argument("--add-scores", action="store_true", help="merge the blind manual scores into sampling_comparison.json")
    args = parser.parse_args()

    if args.instruction:
        set_seed(config.seed)
        model = load_model(None if args.base else config.best_model_path)
        print(generate(model, load_tokenizer(), args.instruction, args.input, args.strategy))
    elif args.add_scores:
        add_scores()
    else:
        run_sampling_comparison()
