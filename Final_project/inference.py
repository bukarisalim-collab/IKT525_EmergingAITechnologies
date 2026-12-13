# Generate responses + Section 2.3 sampling comparison
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForCausalLM

import config
from data import build_prompt

device = "cuda"

# the three strategies for 2.3, greedy is also used for the 2.2 evaluation.
# llama's own generation_config has do_sample=True, temperature=0.6, top_p=0.9,
# so every setting is given explicitly here to override it
sampling_strategies = {
    "greedy": {"do_sample": False, "temperature": None, "top_p": None},
    "temperature_0.7": {"do_sample": True, "temperature": config.temperature, "top_p": 1.0},
    "top_p_0.9": {"do_sample": True, "temperature": 1.0, "top_p": config.top_p},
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
def generate(model, tokenizer, instruction, input_text="", strategy="greedy"):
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
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# TODO
# - 10 new prompts NOT from alpaca (question, creative, reasoning, coding, ...)
# - run each prompt with:
#     greedy
#     temperature = 0.7
#     top_p = 0.9
# - manual 1-5 score + note what went wrong
# - save -> outputs/generations/sampling_comparison.json
