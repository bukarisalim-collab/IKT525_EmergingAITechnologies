# Generate responses + Section 2.3 sampling comparison

# TODO
# - load base model + LoRA adapter from outputs/best_model.pt
# - generate function (format prompt, return only the response part)
# - 10 new prompts NOT from alpaca (question, creative, reasoning, coding, ...)
# - run each prompt with:
#     greedy
#     temperature = 0.7
#     top_p = 0.9
# - manual 1-5 score + note what went wrong
# - save -> outputs/generations/sampling_comparison.json
