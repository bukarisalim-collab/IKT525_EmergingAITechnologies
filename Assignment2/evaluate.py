#!/usr/bin/env python3
"""
Evaluation script for Assignment 2.

Usage:
    python evaluate.py --test test_split.parquet --checkpoint best_model.pt --out results/

Writes to --out:
    metrics.json            accuracy, macro-F1, per-class precision/recall/F1
    confusion_matrix.png    confusion-matrix heatmap (300 DPI)
The LAST line printed to standard output must be:  accuracy: 0.xxxx
The results must match the test accuracy and per-class metrics in your report.
"""

import argparse
import json
import os
import sys

#TODO: Make the remaining necessary imports
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Class names in label-id order (0-13). Do not re-map the label ids.
# Hard-coded on purpose: do not rely on a 'label_name' column in the test split.
CLASS_NAMES = [
    "Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
    "MeanOfTransportation", "Building", "NaturalPlace", "Village", "Animal",
    "Plant", "Album", "Film", "WrittenWork",
]
NUM_LABELS = len(CLASS_NAMES)

# TODO: Set these to EXACTLY the values you used in training
MAX_LENGTH = 129 # TODO
BATCH_SIZE = 16


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned DistilBERT checkpoint.")
    parser.add_argument("--test", required=True, help="Path to your test split (test_split.parquet)")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--out", required=True, help="Output directory for results")
    return parser.parse_args()


def setup_device():
    """Select CUDA when available and otherwise use the CPU."""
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


def load_model_and_tokenizer(checkpoint_path, device):
    """Construct the model, load the saved weights, and return model and tokenizer."""
    # TODO: Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    # TODO: Construct the model architecture from 'distilbert-base-uncased'
    #       with num_labels=NUM_LABELS
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=NUM_LABELS,
    )

    # Load saved weights (works on CPU-only machines because of map_location, modify for GPU if needed)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.float()

    model.to(device)
    model.eval()
    return model, tokenizer


def evaluate_model(model, tokenizer, test_file, out_dir, device):
    """
    Evaluate model on your test split and write all outputs to out_dir.

    Args:
        model: Loaded DistilBERT model
        tokenizer: DistilBERT tokenizer
        test_file: Path to your test split (test_split.parquet)
        out_dir: Output directory
        device: torch.device

    Returns:
        accuracy: float
    """
    os.makedirs(out_dir, exist_ok=True)

    # Load test data
    df_test = pd.read_parquet(test_file)
    true_labels = df_test["label"].to_numpy()

    # TODO: Prepare test data
    # Apply EXACTLY the same title/content handling, tokenisation and MAX_LENGTH
    # as in training. Duplicate the code here; do not import from the notebook.
    # Pad dynamically per batch and pass the attention mask to the model.
    test_texts = (
        df_test["title"].fillna("")
        + ". "
        + df_test["content"].fillna("")
    ).tolist()

    # TODO: Calculate predictions (no gradients; batch the inputs)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(test_texts), BATCH_SIZE):
            batch_texts = test_texts[start:start + BATCH_SIZE]
            batch_inputs = [
                tokenizer(
                    text,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    padding=False,
                )
                for text in batch_texts
            ]
            padded_inputs = tokenizer.pad(
                batch_inputs,
                padding=True,
                return_tensors="pt",
            )
            padded_inputs = {
                name: value.to(device)
                for name, value in padded_inputs.items()
            }
            outputs = model(**padded_inputs)
            predictions.extend(
                outputs.logits.argmax(dim=-1).cpu().tolist()
            )

    # TODO: Calculate metrics
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=list(range(NUM_LABELS)),
        average=None,
        zero_division=0,
    )
    macro_f1 = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=list(range(NUM_LABELS)),
        average="macro",
        zero_division=0,
    )[2]

    # TODO: Create confusion matrix (use labels=list(range(NUM_LABELS)))
    cm = confusion_matrix(
        true_labels,
        predictions,
        labels=list(range(NUM_LABELS)),
    )

    # Print per-class metrics
    print("Per-class metrics:")
    # TODO: Print precision, recall, F1 and support for each class in CLASS_NAMES
    per_class = {}
    for class_name, class_precision, class_recall, class_f1, class_support in zip(
        CLASS_NAMES,
        precision,
        recall,
        f1,
        support,
    ):
        print(
            f"{class_name}: "
            f"precision={class_precision:.4f}, "
            f"recall={class_recall:.4f}, "
            f"F1={class_f1:.4f}, "
            f"support={class_support}"
        )
        per_class[class_name] = {
            "precision": float(class_precision),
            "recall": float(class_recall),
            "f1": float(class_f1),
            "support": int(class_support),
        }

    # TODO: Write metrics.json with keys: accuracy, macro_f1, per_class
    #       per_class maps each class name to {precision, recall, f1, support}
    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    # TODO: Save confusion matrix heatmap with CLASS_NAMES as tick labels
    plt.figure(figsize=(12, 10))
    # TODO: Create heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return accuracy


if __name__ == "__main__":
    args = parse_args()

    device = setup_device()

    # Load model
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, device)

    # Evaluate
    accuracy = evaluate_model(model, tokenizer, args.test, args.out, device)

    # Must be the LAST line of standard output
    print(f"accuracy: {accuracy:.4f}")
