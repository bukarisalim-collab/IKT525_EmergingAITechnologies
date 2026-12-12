import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from transformers import CLIPModel, CLIPProcessor

from Main import ALPHA_OVER_RANK, MODEL_ID, apply_lora_to_unet, setup_device


PROJECT_DIR = Path(__file__).resolve().parent
PROMPTS_PATH = PROJECT_DIR / "prompts.txt"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "evaluation"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
EVAL_SEED = 747
NUM_IMAGES = 50
INFERENCE_STEPS = 25
GUIDANCE_SCALE = 7.5
COMPARISON_COLUMNS = 10
THUMBNAIL_SIZE = 192


def set_seed(seed):
    """Set every application-level random source used by evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompts(path=PROMPTS_PATH):
    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def make_cases(prompts):
    return [
        (prompts[index % len(prompts)], EVAL_SEED + index)
        for index in range(NUM_IMAGES)
    ]


def load_pipeline(device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def rank_from_path(path):
    match = re.search(r"lora_r(\d+)\.safetensors$", path.name)
    if not match:
        raise ValueError(
            "LoRA file must use the naming format lora_r<rank>.safetensors."
        )
    return int(match.group(1))


def load_lora_pipeline(device, weight_path):
    rank = rank_from_path(weight_path)
    pipeline = load_pipeline(device)
    lora_layers = apply_lora_to_unet(
        pipeline.unet,
        rank=rank,
        alpha=rank * ALPHA_OVER_RANK,
    )
    state_dict = load_file(str(weight_path), device=str(device))
    expected_keys = {
        key
        for name, layer in lora_layers.items()
        for key in (f"{name}.lora_A", f"{name}.lora_B")
    }
    missing_keys = expected_keys - set(state_dict)
    if missing_keys:
        raise ValueError(
            f"{weight_path} is missing {len(missing_keys)} expected LoRA tensors."
        )
    for name, layer in lora_layers.items():
        layer.lora_A.data.copy_(state_dict[f"{name}.lora_A"])
        layer.lora_B.data.copy_(state_dict[f"{name}.lora_B"])
    return pipeline, rank


def generate_images(pipeline, cases, output_dir, device, label):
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
        print(f"{label}: {index + 1}/{len(cases)}")
    return images


def make_comparison(baseline_images, lora_images, cases, path, lora_label):
    rows = (len(cases) + (COMPARISON_COLUMNS // 2) - 1) // (COMPARISON_COLUMNS // 2)
    label_height = 24
    cell_height = THUMBNAIL_SIZE + label_height
    canvas = Image.new(
        "RGB",
        (COMPARISON_COLUMNS * THUMBNAIL_SIZE, rows * cell_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (baseline_image, lora_image) in enumerate(
        zip(baseline_images, lora_images)
    ):
        pair_index = index % (COMPARISON_COLUMNS // 2)
        row = index // (COMPARISON_COLUMNS // 2)
        column = pair_index * 2
        y = row * cell_height
        for image, label in ((baseline_image, "baseline"), (lora_image, lora_label)):
            x = column * THUMBNAIL_SIZE
            canvas.paste(image.convert("RGB").resize((THUMBNAIL_SIZE, THUMBNAIL_SIZE)), (x, y))
            draw.text((x + 4, y + THUMBNAIL_SIZE + 3), f"{index}: {label}", fill="black")
            column += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def score_images(images, prompts, processor, model, device):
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
            scores.append(
                max((image_features * text_features).sum().item(), 0.0) * 100
            )
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one LoRA adapter against the Stable Diffusion baseline."
    )
    parser.add_argument(
        "--lora",
        type=Path,
        required=True,
        help="Relative path to a LoRA adapter, for example weights/lora_r4.safetensors.",
    )
    args = parser.parse_args()
    weight_path = args.lora if args.lora.is_absolute() else PROJECT_DIR / args.lora
    weight_path = weight_path.resolve()
    if not weight_path.is_file():
        parser.error(f"LoRA file does not exist: {args.lora}")

    set_seed(EVAL_SEED)
    device = setup_device()
    prompts = load_prompts()
    cases = make_cases(prompts)
    output_dir = DEFAULT_OUTPUT_DIR / weight_path.stem
    baseline = load_pipeline(device)
    lora_pipeline, rank = load_lora_pipeline(device, weight_path)
    baseline_images = generate_images(
        baseline, cases, output_dir / "baseline", device, "baseline"
    )
    lora_images = generate_images(
        lora_pipeline, cases, output_dir / "lora", device, f"rank {rank}"
    )
    comparison_path = output_dir / "baseline_vs_lora.png"
    make_comparison(
        baseline_images,
        lora_images,
        cases,
        comparison_path,
        f"rank {rank}",
    )

    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
    case_prompts = [prompt for prompt, _ in cases]
    baseline_scores = score_images(
        baseline_images, case_prompts, processor, clip_model, device
    )
    lora_scores = score_images(
        lora_images, case_prompts, processor, clip_model, device
    )
    summary = {
        "model_id": MODEL_ID,
        "lora_file": str(args.lora),
        "lora_rank": rank,
        "clip_model_id": CLIP_MODEL_ID,
        "seed": EVAL_SEED,
        "num_images_per_model": NUM_IMAGES,
        "inference_steps": INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "baseline_mean_clip_score": float(np.mean(baseline_scores)),
        "lora_mean_clip_score": float(np.mean(lora_scores)),
        "comparison_image": str(comparison_path.relative_to(PROJECT_DIR)),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()