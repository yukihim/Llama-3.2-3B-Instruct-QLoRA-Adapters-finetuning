#!/usr/bin/env python3
"""Simple upload script that saves locally first, then uploads"""
import os
import sys
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

log("="*60)
log("Starting Model Save & Upload")
log("="*60)

# Load model
log("Loading model...")
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="grpo_saved_lora",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
log("✓ Model loaded")

# Save 16bit locally
log("\n1. Saving 16bit merged model locally...")
try:
    model.save_pretrained_merged("advanced_finetune_16bit", tokenizer, save_method="merged_16bit")
    log("✓ 16bit model saved to advanced_finetune_16bit/")
except Exception as e:
    log(f"✗ Error: {e}")

# Save GGUFs locally
log("\n2. Saving GGUF models locally...")
try:
    log("  - Saving Q8_0...")
    model.save_pretrained_gguf("advanced_finetune", tokenizer)
    log("  ✓ Q8_0 saved")
except Exception as e:
    log(f"  ✗ Q8_0 Error: {e}")

try:
    log("  - Saving F16...")
    model.save_pretrained_gguf("advanced_finetune", tokenizer, quantization_method="f16")
    log("  ✓ F16 saved")
except Exception as e:
    log(f"  ✗ F16 Error: {e}")

try:
    log("  - Saving Q4_K_M...")
    model.save_pretrained_gguf("advanced_finetune", tokenizer, quantization_method="q4_k_m")
    log("  ✓ Q4_K_M saved")
except Exception as e:
    log(f"  ✗ Q4_K_M Error: {e}")

log("\n" + "="*60)
log("Local saves complete!")
log("="*60)
log("\nNow uploading to HuggingFace...")

# Upload 16bit
log("\n3. Uploading 16bit model...")
try:
    model.push_to_hub_merged(
        "Josuef663/advanced_finetune_16bit",
        tokenizer,
        save_method="merged_16bit",
        token="YOUR_HF_TOKEN_HERE"
    )
    log("✓ 16bit uploaded!")
except Exception as e:
    log(f"✗ Upload error: {e}")
    log("To retry manually: huggingface-cli upload Josuef663/advanced_finetune_16bit ./advanced_finetune_16bit --token=YOUR_TOKEN")

# Upload GGUFs
log("\n4. Uploading GGUF models...")
try:
    model.push_to_hub_gguf(
        "Josuef663/advanced_finetune",
        tokenizer,
        quantization_method=["q4_k_m", "q8_0", "f16"],
        token="YOUR_HF_TOKEN_HERE"
    )
    log("✓ GGUFs uploaded!")
except Exception as e:
    log(f"✗ Upload error: {e}")
    log("To retry manually: huggingface-cli upload Josuef663/advanced_finetune ./advanced_finetune --token=YOUR_TOKEN")

log("\n" + "="*60)
log("✓ Process complete!")
log("="*60)
