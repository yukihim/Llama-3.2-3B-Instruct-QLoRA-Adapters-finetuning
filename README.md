# QLoRA Fine-tuning with GRPO on GSM8K

Fine-tuning Llama 3.2 3B Instruct using QLoRA and GRPO (Group Relative Policy Optimization) on the GSM8K math reasoning dataset.

## 🎯 Overview

This project demonstrates:
- **QLoRA training** with only 186 MB of trainable parameters
- **GRPO** (alignment method) for structured reasoning output
- **GSM8K dataset** for math word problems
- Multiple export formats (LoRA adapters, merged models, GGUF)

## 📊 Model Details

- **Base Model:** meta-llama/Llama-3.2-3B-Instruct
- **Training Method:** GRPO + QLoRA (rank 32)
- **Dataset:** OpenAI GSM8K (grade school math problems)
- **Training Time:** ~500 steps
- **Hardware:** Single GPU with 4-bit quantization

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install unsloth vllm transformers datasets trl
```

### 2. Train the Model

Open and run `train.ipynb` in Jupyter or VS Code.

### 3. Use with Ollama (Easiest)

```bash
cd advanced_finetune_gguf
ollama create gsm8k-math -f Modelfile
ollama run gsm8k-math "What is 15 + 27?"
```

## 📁 Project Structure

```
├── train.ipynb                  # Main training notebook
├── grpo_saved_lora/            # LoRA adapters (186 MB)
│   └── adapter_model.safetensors
├── advanced_finetune_16bit/    # Merged 16-bit model (6.1 GB)
├── advanced_finetune_gguf/     # GGUF quantized models
│   ├── *.Q4_K_M.gguf          # 1.9 GB - Best for local use
│   └── *.F16.gguf             # 6 GB - Highest quality
├── outputs/                    # Training checkpoints
├── upload_*.py                 # Upload scripts for HuggingFace
├── TRAINING_EXPLAINED.md       # Detailed theory and explanations
└── OLLAMA_QUICKSTART.md        # Quick guide for local inference
```

## 🎓 Understanding the Training

### What is QLoRA?

Instead of fine-tuning all 3 billion parameters (requires 48GB VRAM):
- Freeze the base model at 4-bit precision
- Train only small "adapter" layers (~186 MB)
- Achieve similar results with 8-10GB VRAM

### What is GRPO?

Group Relative Policy Optimization - a reinforcement learning method that:
- Trains the model to produce structured outputs
- Uses reward functions to guide behavior
- Produces consistent reasoning format

### Output Format

The model learns to structure its responses:

```
<start_working_out>
Step by step reasoning here...
</end_working_out>

<SOLUTION>final_answer</SOLUTION>
```

## 📦 Export Formats

| Format | Size | Use Case |
|--------|------|----------|
| LoRA adapters | 186 MB | Sharing, research, flexibility |
| Merged 16-bit | 6.1 GB | Production deployment |
| GGUF Q4_K_M | 1.9 GB | **Local use, Ollama** ⭐ |
| GGUF F16 | 6 GB | High accuracy local use |

## 💻 Usage Examples

### Python with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

# Apply LoRA adapter
model = PeftModel.from_pretrained(base, "grpo_saved_lora")

# Use it
messages = [{"role": "user", "content": "What is 15 + 27?"}]
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt")
outputs = model.generate(inputs)
print(tokenizer.decode(outputs[0]))
```

### Ollama (Recommended for Local Use)

```bash
cd advanced_finetune_gguf
ollama create my-math-model -f Modelfile
ollama run my-math-model "Calculate 12 × 8"
```

## 📚 Guides

- **[TRAINING_EXPLAINED.md](TRAINING_EXPLAINED.md)** - Complete theory and concepts
- **[OLLAMA_QUICKSTART.md](OLLAMA_QUICKSTART.md)** - Quick start guide for Ollama
- **[UPLOAD_README.md](UPLOAD_README.md)** - Guide for uploading to HuggingFace

## 🔧 Training Configuration

```python
# Model configuration
max_seq_length = 2048
lora_rank = 32
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", 
                  "gate_proj", "up_proj", "down_proj"]

# Training configuration
learning_rate = 5e-6
batch_size = 1
gradient_accumulation_steps = 4
num_generations = 4
max_steps = 500
```

## 📈 Results

The model learns to:
- ✅ Follow structured output format
- ✅ Show reasoning steps
- ✅ Solve grade-school math problems
- ✅ Extract numerical answers correctly

## 🤝 Contributing

Feel free to:
- Experiment with different hyperparameters
- Try different datasets
- Adjust the reward functions
- Share your results!

## 📝 License

This project uses:
- Llama 3.2 (Meta's license)
- Unsloth (Apache 2.0)
- Your training code and configurations

## 🙏 Acknowledgments

- **Meta AI** for Llama 3.2
- **Unsloth** for efficient fine-tuning
- **OpenAI** for the GSM8K dataset
- **TRL** for GRPO implementation

## 🔗 Resources

- [Unsloth Documentation](https://unsloth.ai)
- [GSM8K Dataset](https://huggingface.co/datasets/openai/gsm8k)
- [Llama 3.2 Model Card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- [GRPO Paper](https://arxiv.org/abs/2402.03300)

---

**Note:** Model files (`.safetensors`, `.gguf`) are excluded from this repository due to size. Train the model yourself or download from HuggingFace (links TBD).
