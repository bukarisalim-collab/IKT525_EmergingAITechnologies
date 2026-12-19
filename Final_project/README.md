# IKT526 Final Project - LoRA fine-tuning of Llama-3.2-1B on Alpaca

## Setup

Python 3.12, tested on one Tesla V100 32GB (no bf16, so training runs in fp16 mixed precision).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Llama-3.2-1B is gated, so you need to accept the license on its Hugging Face page and log in first:

```bash
huggingface-cli login
```

The dataset (`yahma/alpaca-cleaned`) is downloaded automatically. If there is no internet access,
put `alpaca_data_cleaned.json` in `data/` and it is read from there instead.

## How to run

1. `python train.py` - trains rank 4 (the chosen rank) and saves the best checkpoint to `outputs/best_model.pt`
   - `python train.py --all-ranks` - trains every rank in `config.ranks_to_try` (2, 4, 8, 16, 32), ~41 min each
   - `python train.py --rank 16` - a single other rank
2. `python evaluate.py --rank-ppl` - test perplexity for the base model and every rank, writes `outputs/rank_analysis.json`
3. `python evaluate.py` - section 2.2, base vs fine-tuned on 10 test examples
   - `python evaluate.py --check-metrics` - small sanity check of F1 and perplexity
4. `python inference.py` - section 2.3, greedy / temperature 0.7 / top-p 0.9 on the 10 prompts in `ood_prompts.json`
5. Manual scoring: fill in `score` in the two `scoring_sheet.json` files (blind, the model/strategy is hidden),
   then `python evaluate.py --add-scores` and `python inference.py --add-scores`

Generate a single response:

```bash
python inference.py --instruction "Give three tips for staying healthy."
python inference.py --instruction "Translate to Norwegian." --input "Good morning" --strategy top_p_0.9
python inference.py --instruction "..." --base   # base model without the adapter
```

## Files

- `config.py` - hyperparameters, paths and the prompt template
- `train.py` - data loading, 10k/2k/2k split, tokenization (loss only on the response), training loop
  with LoRA, validation every 100 steps, loss curves. `python train.py --check-data` checks the split and token lengths
- `evaluate.py` - test set evaluation (2.2) and rank perplexities
- `inference.py` - model loading, generation, sampling comparison (2.3)
- `ood_prompts.json` - the 10 new prompts for 2.3 (not from Alpaca)
- `data/` - empty, only used for the offline fallback
- `outputs/best_model.pt` - LoRA adapter weights only (rank 4, best validation loss at step 1200)
- `outputs/rank_analysis.json` - training time, peak GPU memory, val loss and test perplexity per rank
- `outputs/plots/loss_curves.png` - train/val loss for all ranks
- `outputs/generations/test_set_evaluation.json` - 2.2 results
- `outputs/generations/sampling_comparison.json` - 2.3 results
- `outputs/generations/blind_scoring*/` - the blind scoring sheets and their keys

## Notes

- Seed: 42 (`config.seed`), used for the data split, training and every generation
- Rank 4 was chosen: lowest validation and test loss of the planned ranks and the least overfitting.
  Rank 2 was added afterwards to check if an even lower rank would do better (it is about the same).
- Generated outputs are cut at the first `###`, since the base model keeps writing new prompt-template
  sections. The uncut text is kept as `raw_output` in `test_set_evaluation.json`.
- `outputs/rank_runs/` (one checkpoint per rank) is not submitted, only the rank 4 adapter is.
