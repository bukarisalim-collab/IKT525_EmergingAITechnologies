# Section 2.2 - base model vs fine-tuned model on the test set

# TODO
# - rebuild the same test split (same seed)
# - load base model and base + LoRA adapter
# - perplexity on response tokens only
# - token-level F1 (bag of tokens, lowercase, strip punctuation)
# - test metrics on a couple of samples first
# - pick 10 diverse test samples (qa, summary, rewrite, code, math, creative...)
# - generate outputs from both models
# - score: ppl, f1, manual 1-5 rubric score
# - mean + std for each metric
# - save -> outputs/generations/test_set_evaluation.json
