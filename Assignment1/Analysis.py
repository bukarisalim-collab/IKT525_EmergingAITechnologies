import json
from pathlib import Path
import gc

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import diffusers
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file
import transformers
from transformers import CLIPModel, CLIPProcessor

from Main import (
    ALPHA_OVER_RANK,
    MODEL_ID,
    RANKS,
    apply_lora_to_unet,
    setup_device,
)


PROJECT_DIR = Path(__file__).resolve().parent
PROMPTS_PATH = PROJECT_DIR / "prompts.txt"
WEIGHTS_DIR = PROJECT_DIR / "weights"
RESULTS_DIR = PROJECT_DIR / "results"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
EVAL_SEED = 747
NUM_IMAGES = 100
INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5


def load_prompts(path=PROMPTS_PATH):
    """Read one fixed evaluation prompt from each non-empty line."""
    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def make_evaluation_cases(prompts):
    """Create the same prompt-seed pairs for every model being compared."""
    return [
        (prompts[index % len(prompts)], EVAL_SEED + index)
        for index in range(NUM_IMAGES)
    ]


def load_pipeline(device):
    """Load the unchanged Stable Diffusion v1.5 baseline pipeline."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipeline = pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def load_rank_pipeline(device, rank):
    """Load the base pipeline and insert one trained rank's LoRA weights."""
    pipeline = load_pipeline(device)
    lora_layers = apply_lora_to_unet(
        pipeline.unet,
        rank=rank,
        alpha=rank * ALPHA_OVER_RANK,
    )
    weight_path = WEIGHTS_DIR / f"lora_r{rank}.safetensors"
    state_dict = load_file(str(weight_path), device=str(device))

    for name, layer in lora_layers.items():
        layer.lora_A.data.copy_(state_dict[f"{name}.lora_A"])
        layer.lora_B.data.copy_(state_dict[f"{name}.lora_B"])

    return pipeline


def generate_images(pipeline, cases, output_dir, device):
    """Generate and save one image for each fixed prompt-seed pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images = []

    for index, (prompt, seed) in enumerate(cases):
        generator = torch.Generator(device=device).manual_seed(seed)
        with torch.inference_mode():
            image = pipeline(
                prompt,
                num_inference_steps=INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
            ).images[0]
        image.save(output_dir / f"sample_{index:03d}.png")
        images.append(image)

    return images


def load_clip_model(device):
    """Load the CLIP implementation used for every model comparison."""
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
    return processor, model


def calculate_clip_scores(images, prompts, processor, model, device):
    """Calculate image-text cosine scores using Hugging Face CLIPModel."""
    scores = []

    for image, prompt in zip(images, prompts):
        inputs = processor(
            text=[prompt],
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.inference_mode():
            image_features = model.get_image_features(pixel_values=inputs.pixel_values)
            text_features = model.get_text_features(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            cosine_score = (image_features * text_features).sum().item()
            score = max(cosine_score, 0.0) * 100
        scores.append(score)

    return scores


def read_training_metrics(rank):
    """Read loss and training-cost data written by Main.py."""
    path = WEIGHTS_DIR / f"metrics_r{rank}.json"
    with path.open(encoding="utf-8") as file:
        metrics = json.load(file)
    if "trainable_parameters" not in metrics:
        weight_path = WEIGHTS_DIR / f"lora_r{rank}.safetensors"
        state_dict = load_file(str(weight_path), device="cpu")
        metrics["trainable_parameters"] = sum(
            tensor.numel() for tensor in state_dict.values()
        )
    metrics.setdefault("base_unet_frozen", True)
    return metrics


def evaluate_model(name, pipeline, cases, processor, clip_model, device):
    """Generate samples, calculate scores, and return summary statistics."""
    output_dir = RESULTS_DIR / "samples" / name
    images = generate_images(pipeline, cases, output_dir, device)
    prompts = [prompt for prompt, _ in cases]
    scores = calculate_clip_scores(
        images, prompts, processor, clip_model, device
    )
    return {
        "model": name,
        "mean_clip_score": float(np.mean(scores)),
        "std_clip_score": float(np.std(scores, ddof=1)),
        "scores": scores,
    }


def plot_clip_scores(results):
    """Plot rank against mean CLIP score with one-standard-deviation bars."""
    rank_results = [result for result in results if result["model"] != "baseline"]
    ranks = [int(result["model"].replace("rank_", "")) for result in rank_results]
    means = [result["mean_clip_score"] for result in rank_results]
    deviations = [result["std_clip_score"] for result in rank_results]

    plt.figure(figsize=(7, 5))
    plt.errorbar(ranks, means, yerr=deviations, marker="o", capsize=4)
    plt.xlabel("LoRA rank")
    plt.ylabel("CLIP score")
    plt.title("CLIP score by LoRA rank")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "clip_score_by_rank.png", dpi=200)
    plt.close()


def smoothed_losses(losses):
    losses = np.asarray(losses, dtype=float)
    window = max(5, len(losses) // 50)
    if window % 2 == 0:
        window += 1
    return np.convolve(losses, np.ones(window) / window, mode="valid")


def plot_training_losses(metrics):
    """Plot all rank loss curves on one pair of identically scaled axes."""
    ranks = sorted(metrics, key=int)
    figure, axis = plt.subplots(figsize=(10, 6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    all_trends = []
    for rank, color in zip(ranks, colors):
        losses = np.asarray(metrics[rank]["losses"], dtype=float)
        trend = smoothed_losses(losses)
        window = len(losses) - len(trend) + 1
        steps = np.arange(window // 2 + 1, len(losses) - window // 2 + 1)
        axis.plot(
            steps,
            trend,
            color=color,
            linewidth=2.2,
            label=f"rank {rank}",
        )
        all_trends.append(trend)
    minimum = min(trend.min() for trend in all_trends)
    maximum = max(trend.max() for trend in all_trends)
    padding = max((maximum - minimum) * 0.05, 0.0005)
    axis.set_ylim(minimum - padding, maximum + padding)
    axis.set_title("Smoothed training loss by LoRA rank")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("MSE training loss")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "training_losses.png", dpi=300)
    plt.close(figure)


def plot_training_loss_differences(metrics):
    """Plot smoothed loss differences relative to the smallest rank."""
    ranks = sorted(metrics, key=int)
    smoothed = {rank: smoothed_losses(metrics[rank]["losses"]) for rank in ranks}
    reference_rank = ranks[0]
    reference = smoothed[reference_rank]
    figure, axis = plt.subplots(figsize=(10, 6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for rank, color in zip(ranks[1:], colors[1:]):
        length = min(len(reference), len(smoothed[rank]))
        axis.plot(
            np.arange(1, length + 1),
            smoothed[rank][:length] - reference[:length],
            color=color,
            linewidth=2,
            label=f"rank {rank} - rank {reference_rank}",
        )
    axis.axhline(
        0,
        color="black",
        linewidth=1,
        alpha=0.7,
        label=f"rank {reference_rank} (reference)",
    )
    axis.set_title(f"Smoothed training-loss difference from rank {reference_rank}")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("MSE difference relative to rank 4")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "training_loss_difference_from_rank4.png", dpi=300)
    plt.close(figure)


def main():
    device = setup_device()
    prompts = load_prompts()
    cases = make_evaluation_cases(prompts)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using {len(prompts)} prompts and {len(cases)} fixed prompt-seed pairs")
    print(f"CLIP implementation: transformers.CLIPModel, {CLIP_MODEL_ID}")
    print(f"diffusers version: {diffusers.__version__}")
    print(f"transformers version: {transformers.__version__}")

    results = []
    clip_processor, clip_model = load_clip_model(device)
    baseline = load_pipeline(device)
    results.append(
        evaluate_model(
            "baseline", baseline, cases, clip_processor, clip_model, device
        )
    )
    del baseline
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    training_metrics = {}
    for rank in RANKS:
        pipeline = load_rank_pipeline(device, rank)
        results.append(
            evaluate_model(
                f"rank_{rank}",
                pipeline,
                cases,
                clip_processor,
                clip_model,
                device,
            )
        )
        training_metrics[str(rank)] = read_training_metrics(rank)
        del pipeline
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rows = [
        {
            "model": result["model"],
            "mean_clip_score": result["mean_clip_score"],
            "std_clip_score": result["std_clip_score"],
        }
        for result in results
    ]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "clip_scores.csv", index=False)
    pd.DataFrame(
        [
            {
                "rank": rank,
                "trainable_parameters": data["trainable_parameters"],
                "wall_clock_seconds": data["wall_clock_seconds"],
                "peak_gpu_memory_mb": data["peak_gpu_memory_mb"],
                "adapter_size_mb": data["adapter_size_mb"],
            }
            for rank, data in training_metrics.items()
        ]
    ).to_csv(RESULTS_DIR / "training_cost.csv", index=False)
    plot_clip_scores(results)
    plot_training_losses(training_metrics)
    plot_training_loss_differences(training_metrics)
    (RESULTS_DIR / "analysis_config.json").write_text(
        json.dumps(
            {
                "clip_model": CLIP_MODEL_ID,
                "clip_implementation": "transformers.CLIPModel non-negative cosine similarity x 100",
                "diffusers_version": diffusers.__version__,
                "transformers_version": transformers.__version__,
                "device": str(device),
                "prompts_file": str(PROMPTS_PATH),
                "num_images_per_model": NUM_IMAGES,
                "inference_steps": INFERENCE_STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "evaluation_seed": EVAL_SEED,
                "smoothing": "moving average with an automatically selected odd window",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS_DIR / "raw_clip_scores.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()