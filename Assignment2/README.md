# Assignment 2 - Fine-tuning DistilBERT on DBpedia-14

## Setup
Python 3.12 was used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The `distilbert-base-uncased` model and tokenizer are downloaded from Hugging Face the first time they are used.

## Evaluation
```bash
python evaluate.py --test test_split.parquet --checkpoint best_model.pt --out results/
```
This writes `results/metrics.json` and `results/confusion_matrix.png`, and prints the test accuracy on the last line. It uses the GPU if one is available, otherwise the CPU.

## Training
`train.ipynb` contains all the code and is saved with outputs. To run it again, put `dataset.parquet` in the same folder and run all cells. This recreates `test_split.parquet` and `best_model.pt`.

## Choices
- Input text: `title + ". " + content`
- Max sequence length: 129 tokens (99th percentile of the training split), with padding per batch
- Effective batch size: 32 (mini-batch 32, 1 accumulation step)
