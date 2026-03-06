reasoning_start = "<start_working_out>"
reasoning_end   = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

system_prompt = \
f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {reasoning_start} and {reasoning_end}.
Then, provide your solution between {solution_start}{solution_end}"""
system_prompt

# Reload base model and load the saved LoRA adapter
print("Loading model and tokenizer...")
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "grpo_saved_lora",  # Path to saved LoRA
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)  # Enable inference mode





# Test the model with a question
print("Testing the model...")
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user",   "content": "What is the sqrt of 101?"},
]

text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must add for generation
    tokenize = False,
)

# Use HuggingFace generation API
# Note: LoRA weights are already active in the model after training
inputs = tokenizer([text], return_tensors="pt").to("cuda")
outputs = model.generate(
    **inputs,
    max_new_tokens = 1024,
    temperature = 0.8,
    top_p = 0.95,
    do_sample = True,
)
output = tokenizer.decode(outputs[0], skip_special_tokens=True)

output






# Merge to 16bit
print("Merging to 16bit...")
if True: model.save_pretrained_merged("advanced_finetune_16bit", tokenizer, save_method = "merged_16bit",)
if True: model.push_to_hub_merged("Josuef663/advanced_finetune_16bit", tokenizer, save_method = "merged_16bit", token = "YOUR_HF_TOKEN_HERE")

# Merge to 4bit
print("Merging to 4bit...")
if False: model.save_pretrained_merged("advanced_finetune_4bit", tokenizer, save_method = "merged_4bit",)
if False: model.push_to_hub_merged("Josuef663/advanced_finetune_4bit", tokenizer, save_method = "merged_4bit", token = "YOUR_HF_TOKEN_HERE")

# Just LoRA adapters
print("Saving just LoRA adapters...")
if False:
    model.save_pretrained("advanced_lora")
    tokenizer.save_pretrained("advanced_lora")
if False:
    model.push_to_hub("Josuef663/advanced_lora", token = "YOUR_HF_TOKEN_HERE")
    tokenizer.push_to_hub("Josuef663/advanced_lora", token = "YOUR_HF_TOKEN_HERE")
    
# Save to 8bit Q8_0
print("Saving to 8bit Q8_0...")
if True: model.save_pretrained_gguf("advanced_finetune", tokenizer,)
# Remember to go to https://huggingface.co/settings/tokens for a token!
# And change hf to your username!
if True: model.push_to_hub_gguf("Josuef663/advanced_finetune", tokenizer, token = "YOUR_HF_TOKEN_HERE")

# Save to 16bit GGUF
print("Saving to 16bit GGUF...")
if True: model.save_pretrained_gguf("advanced_finetune", tokenizer, quantization_method = "f16")
if True: model.push_to_hub_gguf("Josuef663/advanced_finetune", tokenizer, quantization_method = "f16", token = "YOUR_HF_TOKEN_HERE")

# Save to q4_k_m GGUF
print("Saving to q4_k_m GGUF...")
if True: model.save_pretrained_gguf("advanced_finetune", tokenizer, quantization_method = "q4_k_m")
if True: model.push_to_hub_gguf("Josuef663/advanced_finetune", tokenizer, quantization_method = "q4_k_m", token = "YOUR_HF_TOKEN_HERE")

# Save to multiple GGUF options - much faster if you want multiple!
print("Saving to multiple GGUF options...")
if True:
    model.push_to_hub_gguf(
        "Josuef663/advanced_finetune", # Change hf to your username!
        tokenizer,
        quantization_method = ["q4_k_m", "q8_0", "q5_k_m",],
        token = "YOUR_HF_TOKEN_HERE",
    )