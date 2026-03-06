#!/usr/bin/env python3
"""Upload only GGUF files to HuggingFace (16bit already saved locally)"""
from datetime import datetime
from huggingface_hub import HfApi, create_repo
import os

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN_HERE"  # Get from https://huggingface.co/settings/tokens
REPO_NAME = "YOUR_USERNAME/your-model-name"

log("="*60)
log("Uploading GGUF Models to HuggingFace")
log("="*60)

# Check if GGUF files exist
if not os.path.exists("advanced_finetune_gguf"):
    log("✗ ERROR: advanced_finetune_gguf/ folder not found!")
    exit(1)

gguf_files = [f for f in os.listdir("advanced_finetune_gguf") if f.endswith(".gguf")]
log(f"\nFound {len(gguf_files)} GGUF files:")
for f in gguf_files:
    size_gb = os.path.getsize(f"advanced_finetune_gguf/{f}") / (1024**3)
    log(f"  - {f} ({size_gb:.2f} GB)")

# Create repo if needed
log(f"\nCreating/checking repository: {REPO_NAME}")
try:
    create_repo(REPO_NAME, token=HF_TOKEN, exist_ok=True, private=False)
    log("✓ Repository ready")
except Exception as e:
    log(f"⚠ Repository may already exist: {e}")

# Upload GGUF folder
log(f"\nUploading GGUF files to {REPO_NAME}...")
log("This may take 10-30 minutes depending on your connection...")

try:
    api = HfApi()
    api.upload_folder(
        folder_path="advanced_finetune_gguf",
        repo_id=REPO_NAME,
        token=HF_TOKEN,
        commit_message="Upload GGUF models (Q4_K_M, F16)",
        repo_type="model"
    )
    log("✓ GGUF files uploaded successfully!")
except Exception as e:
    log(f"✗ Upload error: {e}")
    log("\nTo retry manually, run:")
    log(f"  huggingface-cli upload {REPO_NAME} ./advanced_finetune_gguf --token={HF_TOKEN}")
    exit(1)

log("\n" + "="*60)
log("✓ GGUF Upload Complete!")
log("="*60)
log(f"\nView your model at: https://huggingface.co/{REPO_NAME}")
