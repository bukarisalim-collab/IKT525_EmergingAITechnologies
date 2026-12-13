# Hyperparameters and paths, everything else imports from here
from pathlib import Path

# seed (write this in the report too)
seed = 42

# model: meta-llama/Llama-3.2-1B, fp16, max seq length
model_id = "meta-llama/Llama-3.2-1B"
max_length = 768  # longest train example is 582 tokens, only 1 val example is longer
# the V100 has no bf16 support, so we train with fp16 mixed precision instead
use_fp16 = True

# data: yahma/alpaca-cleaned, 10k train / 2k val / 2k test
dataset_id = "yahma/alpaca-cleaned"
n_train = 10_000
n_val = 2_000
n_test = 2_000

# prompt template (with input / without input)
# same wording as the original Alpaca repo (params: instruction,input,output)
prompt_with_input = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
prompt_no_input = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# lora: rank, alpha, dropout, target modules
lora_rank = 4  # chosen after the rank analysis: lowest val and test loss, least overfitting
lora_alpha_ratio = 2  # alpha = 2 * rank, so the scaling alpha/r is the same for every rank
lora_dropout = 0.05
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# ranks to try for the rank analysis, e.g. 4, 8, 16, 32
# rank 2 was added after the first runs, since the lowest rank (4) came out best
ranks_to_try = [2, 4, 8, 16, 32]

# training: 3 epochs, batch size, grad accumulation, lr, warmup, eval steps
epochs = 3
batch_size = 8
grad_accum_steps = 2  # effective batch size 16
learning_rate = 2e-4
weight_decay = 0.0
warmup_ratio = 0.03
lr_scheduler = "cosine"
max_grad_norm = 1.0
eval_steps = 100  # in optimizer steps, about 6 evals per epoch

# generation: max new tokens, temperature 0.7, top_p 0.9
max_new_tokens = 256
temperature = 0.7
top_p = 0.9

# paths: data/, outputs/best_model.pt, outputs/generations/, outputs/plots/
project_dir = Path(__file__).parent
data_dir = project_dir / "data"
output_dir = project_dir / "outputs"
best_model_path = output_dir / "best_model.pt"
runs_dir = output_dir / "rank_runs"  # one folder per rank, for the rank analysis
generations_dir = output_dir / "generations"
plots_dir = output_dir / "plots"
