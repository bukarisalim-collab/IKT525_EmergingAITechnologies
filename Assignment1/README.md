# Assignment 1

This project trains LoRA adapters for Stable Diffusion v1.5 on the Microsoft Fluent UI Emoji dataset, then compares the baseline model with LoRA ranks 4, 16, and 32.

## Requirements

- Python 3.12
- An NVIDIA GPU is recommended. The verified environment uses a Tesla V100 with an NVIDIA driver supporting CUDA 12.4 or newer.
- At least several GB of free disk space for the Stable Diffusion and CLIP model downloads.
- Internet access for the Hugging Face dataset and model downloads.

The project uses PyTorch 2.5.1 because it includes kernels for the Tesla V100's compute capability 7.0. Newer PyTorch wheels may drop V100 support.

## Setup

From this directory:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

Verify the GPU before starting the full run:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

The expected result is `True` followed by the GPU name. If no CUDA GPU is available, the scripts fall back to CPU, but training and evaluation will be substantially slower.

## Run Order

### 1. Train the LoRA adapters

```bash
python Main.py
```

`Main.py` downloads the training dataset and Stable Diffusion v1.5 on the first run. It trains 2,500 steps for each rank and reads the matching caption from the dataset `text` column. The generated files are written to `weights/`:

- `lora_r4.safetensors`
- `lora_r16.safetensors`
- `lora_r32.safetensors`
- `metrics_r4.json`, `metrics_r16.json`, and `metrics_r32.json`

To guarantee a completely clean retraining run, remove generated weights and metrics first:

```bash
rm -f weights/lora_r*.safetensors weights/metrics_r*.json
```

A successfully completed rank overwrites its existing files. Files for ranks that have not completed remain unchanged if the run is interrupted.

### 2. Evaluate the models

After all three rank files and metrics files exist:

```bash
python Analysis.py
```

`Analysis.py` evaluates the baseline and each trained rank on the fixed prompts and seeds in `prompts.txt`. The current configuration generates 100 images per model using 30 inference steps and guidance scale 7.5. It also downloads the CLIP model on first use.

Results are written to `results/`:

- `clip_scores.csv`
- `training_cost.csv`
- `raw_clip_scores.json`
- `analysis_config.json`
- `clip_score_by_rank.png`
- `training_losses.png`
- `training_loss_difference_from_rank4.png`
- Generated samples under `results/samples/`

For the reproducibility check, evaluate one adapter against the baseline with:

```bash
python evaluate.py --lora weights/lora_r4.safetensors
```

This command uses 50 fixed prompt-seed cases, saves baseline and LoRA samples under `evaluation/`, and creates a side-by-side image at `evaluation/lora_r4/baseline_vs_lora.png`.

### 3. Reproduce one baseline-versus-LoRA comparison

The archive also contains a standalone evaluator that accepts one adapter and
requires no source edits or login to an external service:

```bash
python evaluate.py --lora weights/lora_r4.safetensors
```

The command uses the public Stable Diffusion and CLIP model identifiers, fixed
seed `747`, 50 images per model, 25 inference steps, and guidance scale `7.5`.
It saves the baseline images, LoRA images, a side-by-side visual comparison,
and a JSON summary under `evaluation/lora_r4/`. The same command works for
`lora_r16.safetensors` and `lora_r32.safetensors`.

## Prompts

`prompts.txt` is used for evaluation. During training, each image uses its matching caption from the dataset `text` column. During analysis, the evaluation prompts are paired with fixed seeds so the baseline and LoRA models are compared consistently.

## Reproducibility

Training uses seed `42`. The main analysis uses evaluation seed `747`, 100 images per model, 30 inference steps, and guidance scale `7.5`. The standalone `evaluate.py` reproducibility command uses the same evaluation seed, 50 images per model, 25 inference steps, and guidance scale `7.5`.
