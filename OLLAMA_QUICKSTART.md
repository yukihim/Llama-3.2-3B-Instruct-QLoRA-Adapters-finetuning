# 🚀 Quick Start: Use Your Trained Model with Ollama

## ✅ What You Need to Know

**The QLoRA layer:** `grpo_saved_lora/adapter_model.safetensors` (186 MB)
**For Ollama:** Use the GGUF file (already has base + adapter merged!)

---

## 📦 Step 1: Import to Ollama

```bash
cd /mnt/d/WORK/_OTHERS/_SIDE_PROJECTS/qlora/advanced_finetune_gguf
ollama create gsm8k-math -f Modelfile
```

Output should be:
```
✓ parsing modelfile
✓ creating model
success
```

---

## 🎮 Step 2: Test Your Model

### Basic test:
```bash
ollama run gsm8k-math "What is 15 + 27?"
```

### Math problem (like training data):
```bash
ollama run gsm8k-math "If John has 5 apples and buys 3 more, then gives 2 to his friend, how many does he have?"
```

Expected output format:
```
<start_working_out>
John starts with 5 apples.
He buys 3 more: 5 + 3 = 8
He gives 2 away: 8 - 2 = 6
</end_working_out>

<SOLUTION>6</SOLUTION>
```

---

## 🔍 Understanding the Files

### You Have 3 Formats:

**1. LoRA Adapters (186 MB)** - `grpo_saved_lora/`
```
adapter_model.safetensors  ← THIS IS THE QLORA LAYER
```
- What: Only the trained weights (the "patch")
- Use: Load base model + apply this
- Share: Easiest to share online (tiny size)

**2. Merged Model (6.1 GB)** - `advanced_finetune_16bit/`
```
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
```
- What: Complete model (base + adapter baked in)
- Use: Load directly, no base needed

**3. GGUF (1.9 GB)** - `advanced_finetune_gguf/` ⭐ FOR OLLAMA
```
llama-3.2-3b-instruct.Q4_K_M.gguf  ← Use this one!
```
- What: Complete model, compressed for local use
- Use: Import to Ollama (no base needed!)

---

## 💡 Theory in Simple Terms

### What happened during training:

```
┌──────────────────────────────────────┐
│  Llama 3.2 3B Instruct              │
│  (Meta's pre-trained model)          │
│  Can: General chat, follow instruct  │
└──────────────────────────────────────┘
              +
┌──────────────────────────────────────┐
│  Your QLoRA Training (GRPO)          │
│  New skill: Math reasoning           │
│  + Structured output format          │
│  (186 MB of adapter weights)         │
└──────────────────────────────────────┘
              =
┌──────────────────────────────────────┐
│  Your Trained Model                  │
│  Can: Everything base model could    │
│  + Math problems with <SOLUTION>     │
└──────────────────────────────────────┘
```

### The magic of QLoRA:

Instead of training 3 billion parameters (❌ needs 48GB VRAM):
```
Train only 186 million parameters (✅ needs ~8GB VRAM)
```

### How it combines:

**Option A: LoRA format (need both files)**
```python
output = base_model(input) + lora_adapter(input)
```

**Option B: Merged format (one file)**
```python
output = merged_model(input)  # Already combined!
```

**Option C: GGUF (for Ollama)**
```
Already merged + compressed → Ready to use!
```

---

## 📋 Ollama Commands Cheat Sheet

```bash
# Import your model
ollama create gsm8k-math -f Modelfile

# Run it
ollama run gsm8k-math "Your question here"

# List your models
ollama list

# Delete if needed
ollama rm gsm8k-math

# Check model info
ollama show gsm8k-math
```

---

## 🎯 Common Questions Answered

### Q: "Which file is the QLoRA layer?"
**A:** `grpo_saved_lora/adapter_model.safetensors` (186 MB)

### Q: "Does the GGUF file have everything?"
**A:** YES! Base model + your training, all in one compressed file.

### Q: "Do I need to load the base model separately?"
**A:** 
- For LoRA format: YES
- For merged/GGUF: NO (it's already inside!)

### Q: "How was the post-trained model made?"
**A:** 
1. Started with Meta's pre-trained Llama 3.2 3B
2. Added small LoRA layers (kept base frozen)
3. Trained only those layers on GSM8K
4. Merged them together → post-trained model

### Q: "Why 3 formats?"
**A:**
- **LoRA**: For sharing (186 MB vs 6 GB!)
- **Merged**: For deployment (one file, easy)
- **GGUF**: For local use (compressed, Ollama-ready)

---

## ✨ Try It Now!

```bash
cd /mnt/d/WORK/_OTHERS/_SIDE_PROJECTS/qlora/advanced_finetune_gguf
ollama create my-math-model -f Modelfile
ollama run my-math-model "What is 25% of 80?"
```

Your model should respond with structured reasoning! 🎉

---

## 📚 Files Summary

| File | Size | Purpose |
|------|------|---------|
| `adapter_model.safetensors` | 186 MB | **The QLoRA layer** (trained weights) |
| `advanced_finetune_16bit/` | 6.1 GB | Base + adapter merged (full model) |
| `Q4_K_M.gguf` | 1.9 GB | Merged + compressed → **Use with Ollama** |

The GGUF file is your complete trained model, ready to use! 🚀
