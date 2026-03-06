#!/bin/bash
# Manual upload script for 16bit model using HuggingFace CLI
# This is more reliable than the Python API for large files

HF_TOKEN="YOUR_HUGGINGFACE_TOKEN_HERE"  # Get from https://huggingface.co/settings/tokens
REPO_NAME="YOUR_USERNAME/your-model-name"
LOCAL_FOLDER="advanced_finetune_16bit"

echo "=========================================="
echo "Uploading 16bit Model to HuggingFace"
echo "=========================================="
echo ""
echo "Repository: $REPO_NAME"
echo "Local folder: $LOCAL_FOLDER"
echo ""

# Check if folder exists
if [ ! -d "$LOCAL_FOLDER" ]; then
    echo "✗ ERROR: $LOCAL_FOLDER not found!"
    exit 1
fi

echo "Folder contents:"
ls -lh "$LOCAL_FOLDER"
echo ""
echo "Starting upload..."
echo "This will take 15-30 minutes for 6.1 GB"
echo ""

# Upload with retry logic
upload_16bit() {
    huggingface-cli upload "$REPO_NAME" "$LOCAL_FOLDER" \
        --token="$HF_TOKEN" \
        --repo-type=model \
        --commit-message="Upload 16bit merged model"
}

# Try up to 3 times
for i in {1..3}; do
    echo "Attempt $i/3..."
    if upload_16bit; then
        echo ""
        echo "=========================================="
        echo "✓ 16bit Model Uploaded Successfully!"
        echo "=========================================="
        echo ""
        echo "View at: https://huggingface.co/$REPO_NAME"
        exit 0
    else
        echo "Upload failed. Attempt $i/3"
        if [ $i -lt 3 ]; then
            echo "Waiting 60s before retry..."
            sleep 60
        fi
    fi
done

echo ""
echo "✗ Upload failed after 3 attempts"
echo ""
echo "You can retry manually with:"
echo "  huggingface-cli upload $REPO_NAME ./$LOCAL_FOLDER --token=$HF_TOKEN"
