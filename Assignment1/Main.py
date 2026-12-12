from io import BytesIO
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionPipeline
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


MODEL_ID = "runwayml/stable-diffusion-v1-5"
DATASET_PATH = (
    "hf://datasets/Norod78/microsoft-fluentui-emoji-512-whitebg/"
    "data/train-00000-of-00001-c0f95ace4411d3e5.parquet"
)

# Parameters

RANKS = [4, 16, 32]
ALPHA_OVER_RANK = 1.0 
SEED = 42
IMAGE_SIZE = 512
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
NUM_STEPS = 2500
OUTPUT_DIR = Path(__file__).resolve().parent / "weights"
PROMPTS_PATH = Path(__file__).resolve().parent / "prompts.txt"



# Device and data

def setup_device():
    """Select CUDA when available and print the selected hardware."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("GPU acceleration enabled.")
        print(f"Available GPUs: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(index)
            memory = torch.cuda.get_device_properties(index).total_memory / 1e9
            print(f"GPU {index}: {name} ({memory:.1f} GB)")
        return device

    print("No GPU detected; using CPU.")
    return torch.device("cpu")


def set_seed(seed):
    """Make the rank experiments start from the same random state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(dataset_path=DATASET_PATH):
    """Load the emoji parquet file."""
    data = pd.read_parquet(dataset_path)
    print("Dataset columns:", list(data.columns))
    print(f"Number of examples: {len(data)}")
    return data


def load_prompts(path=PROMPTS_PATH):
    """Read the training prompts from prompts.txt."""
    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts

#legg annet sted?
def decode_image(value):
    """Convert the image formats commonly returned by parquet into RGB."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if isinstance(value, dict) and "bytes" in value:
        value = value["bytes"]

    if isinstance(value, (bytes, bytearray)):
        return Image.open(BytesIO(value)).convert("RGB")

    raise TypeError(f"Unsupported image value: {type(value)!r}")
#

class EmojiDataset(Dataset):
    """Resize and normalize images, and use each row's matching caption."""

    def __init__(
        self,
        dataframe,
        image_column="image",
        caption_column="text",
        image_size=IMAGE_SIZE,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_column = image_column
        self.caption_column = caption_column
        missing_columns = {
            image_column,
            caption_column,
        } - set(self.dataframe.columns)
        if missing_columns:
            raise ValueError(
                f"Dataset is missing required columns: {sorted(missing_columns)}"
            )
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = self.transform(decode_image(row[self.image_column]))

        caption = str(row[self.caption_column]).strip()
        if not caption:
            raise ValueError(f"Empty caption at dataset row {index}.")

        return {"pixel_values": image, "caption": caption}


def collate_batch(batch, tokenizer):
    """Stack images and tokenize captions for one training batch."""
    captions = [item["caption"] for item in batch]
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    tokens = tokenizer(
        captions,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return {
        "pixel_values": pixel_values,
        "input_ids": tokens.input_ids,
    }


# LoRA implementation and UNet injection

class LoRALayer(torch.nn.Module):
    """A trainable low-rank update wrapped around a frozen Linear layer."""

    def __init__(self, original_layer, rank, alpha):
        super().__init__()
        if not isinstance(original_layer, torch.nn.Linear):
            raise TypeError("This LoRA layer currently supports Linear modules only.")

        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        device = original_layer.weight.device

        self.original_layer.requires_grad_(False)
        self.lora_A = torch.nn.Parameter(
            torch.randn(rank, original_layer.in_features, dtype=torch.float32, device=device)
            * 0.01
        )
        self.lora_B = torch.nn.Parameter(
            torch.zeros(original_layer.out_features, rank, dtype=torch.float32, device=device)
        )

    def forward(self, x):
        base_output = self.original_layer(x)
        update = (self.alpha / self.rank) * (self.lora_B @ self.lora_A)
        return base_output + F.linear(x, update.to(dtype=x.dtype))


def apply_lora_to_unet(unet, rank, alpha, target_modules=None):
    """Replace selected UNet attention projections with LoRA layers."""
    if target_modules is None:
        target_modules = ("to_q", "to_k", "to_v", "to_out.0")

    unet.requires_grad_(False)
    lora_layers = {}

    def replace_children(module, prefix=""):
        for child_name, child in list(module.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            matches_target = any(
                full_name == target or full_name.endswith(f".{target}")
                for target in target_modules
            )

            if matches_target and isinstance(child, torch.nn.Linear):
                lora_layer = LoRALayer(child, rank, alpha)
                setattr(module, child_name, lora_layer)
                lora_layers[full_name] = lora_layer
            else:
                replace_children(child, full_name)

    replace_children(unet)
    if not lora_layers:
        raise RuntimeError("No matching UNet Linear layers were found for LoRA.")
    return lora_layers


def get_trainable_parameters(unet):
    """Return only LoRA parameters, excluding the frozen UNet weights."""
    parameters = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("No trainable LoRA parameters were found.")
    return parameters


# Diffusion model and training

def load_training_components(model_id, device, rank):
    """Load the pipeline and freeze every component except the LoRA adapters."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipeline = pipeline.to(device)

    unet = pipeline.unet
    lora_layers = apply_lora_to_unet(
        unet,
        rank=rank,
        alpha=rank * ALPHA_OVER_RANK,
    )
    text_encoder = pipeline.text_encoder
    vae = pipeline.vae
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.eval()
    vae.eval()
    unet.train()

    components = {
        "unet": unet,
        "vae": vae,
        "text_encoder": text_encoder,
        "tokenizer": pipeline.tokenizer,
        "scheduler": DDPMScheduler.from_config(pipeline.scheduler.config),
        "lora_layers": lora_layers,
        "dtype": dtype,
    }
    del pipeline
    return components


def save_lora_weights(lora_layers, path):
    """Save only adapter weights as compact FP16 safetensors."""
    state_dict = {}
    for name, layer in lora_layers.items():
        state_dict[f"{name}.lora_A"] = layer.lora_A.detach().cpu().half().contiguous()
        state_dict[f"{name}.lora_B"] = layer.lora_B.detach().cpu().half().contiguous()

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(path))
    print(f"Saved LoRA weights to {path}")


def train_one_rank(
    dataframe,
    rank,
    device,
    model_id=MODEL_ID,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_steps=NUM_STEPS,
    seed=SEED,
):
    """Train one rank using the shared experiment settings."""
    set_seed(seed)
    components = load_training_components(model_id, device, rank)
    unet = components["unet"]
    vae = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer = components["tokenizer"]
    scheduler = components["scheduler"]
    dtype = components["dtype"]

    dataset = EmojiDataset(dataframe)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=lambda batch: collate_batch(batch, tokenizer),
    )
    trainable_parameters = get_trainable_parameters(unet)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    latent_generator = torch.Generator(device=device).manual_seed(seed + 1)
    diffusion_generator = torch.Generator(device=device).manual_seed(seed + 2)
    losses = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()

    print(f"\nTraining rank {rank} with {len(components['lora_layers'])} LoRA layers")
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_parameters):,}")

    data_iterator = iter(dataloader)
    for step in range(1, num_steps + 1):
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(dataloader)
            batch = next(data_iterator)

        pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
        input_ids = batch["input_ids"].to(device)

        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample(
                generator=latent_generator
            )
            latents = latents * 0.18215
            text_embeddings = text_encoder(input_ids)[0]

        noise = torch.randn(
            latents.shape,
            generator=diffusion_generator,
            device=device,
            dtype=latents.dtype,
        )
        timesteps = torch.randint(
            0,
            scheduler.config.num_train_timesteps,
            (latents.shape[0],),
            device=device,
            generator=diffusion_generator,
        ).long()
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            noise_prediction = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text_embeddings,
            ).sample
            loss = F.mse_loss(noise_prediction.float(), noise.float())

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())

        if step == 1 or step % 50 == 0:
            print(f"rank={rank}, step={step}/{num_steps}, loss={loss.item():.4f}")

    elapsed_seconds = time.perf_counter() - start_time
    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    output_path = OUTPUT_DIR / f"lora_r{rank}.safetensors"
    save_lora_weights(components["lora_layers"], output_path)
    trainable_parameter_count = sum(
        parameter.numel() for parameter in trainable_parameters
    )
    metrics = {
        "rank": rank,
        "num_steps": num_steps,
        "trainable_parameters": trainable_parameter_count,
        "base_unet_frozen": True,
        "wall_clock_seconds": elapsed_seconds,
        "peak_gpu_memory_mb": peak_memory_mb,
        "adapter_size_mb": output_path.stat().st_size / (1024 ** 2),
        "losses": losses,
    }
    metrics_path = OUTPUT_DIR / f"metrics_r{rank}.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Saved training metrics to {metrics_path}")
    return output_path


def run_rank_experiments(dataframe, device):
    """Train each requested rank with identical settings and seeds."""
    output_paths = []
    for rank in RANKS:
        output_paths.append(train_one_rank(dataframe, rank, device))
    return output_paths


def main():
    device = setup_device()
    data = load_data()
    sample = EmojiDataset(data)[0]["pixel_values"]
    print(f"Processed sample: shape={tuple(sample.shape)}, dtype={sample.dtype}")
    print(f"Training device: {device}")

    # Start rank experiments
    run_rank_experiments(data, device)


if __name__ == "__main__":
    main()

