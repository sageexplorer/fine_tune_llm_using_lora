# 🚀 Lightweight Fine-Tuning with LoRA

A parameter-efficient fine-tuning project using **LoRA (Low-Rank Adaptation)** to adapt GPT-2 for sentiment analysis on the IMDb movie reviews dataset.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.0+-yellow.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Technical Choices](#technical-choices)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Acknowledgments](#acknowledgments)

---

## 🎯 Overview

This project demonstrates **Parameter-Efficient Fine-Tuning (PEFT)** using the Hugging Face `peft` library. Instead of fine-tuning all 124 million parameters of GPT-2, we use **LoRA** to train only **~0.24%** of the parameters, achieving significant performance improvements with minimal computational resources.

### What is LoRA?

**LoRA (Low-Rank Adaptation)** injects trainable low-rank matrices into transformer layers, allowing efficient fine-tuning without modifying the original model weights. This approach:
- ✅ Reduces training time and memory usage
- ✅ Enables fine-tuning on consumer hardware
- ✅ Preserves the original model (saves only adapter weights)
- ✅ Achieves comparable performance to full fine-tuning

---

## 🌟 Key Features

- **Efficient Training**: Only 0.24% of parameters trained (~300K out of 124M)
- **Rapid Fine-Tuning**: Completes in minutes on modest hardware
- **Minimal Storage**: Adapter weights are only a few MB (vs. 500MB full model)
- **Binary Sentiment Classification**: Positive/Negative movie review detection
- **Comprehensive Evaluation**: Before/after comparison with clear metrics

---

## 🔧 Technical Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **PEFT Technique** | LoRA (Low-Rank Adaptation) | Most stable and widely-compatible method; works with all model architectures |
| **Model** | GPT-2 (`gpt2`) | Lightweight (124M params), well-documented, perfect for workspace constraints |
| **Dataset** | IMDb Movie Reviews | 50K balanced reviews; clear binary classification task |
| **Evaluation Metric** | Accuracy | Simple, interpretable metric for binary classification |
| **Training Samples** | 2,000 (subset) | Balances training time with performance in limited workspace |
| **Test Samples** | 500 (subset) | Sufficient for reliable evaluation |

### LoRA Configuration
```python
LoraConfig(
    r=8,                          # Rank of low-rank matrices
    lora_alpha=32,                # Scaling factor
    target_modules=["c_attn"],    # Target GPT-2 attention layers
    lora_dropout=0.1,             # Regularization
    bias="none",                  # Don't train bias parameters
    task_type="SEQ_CLS"           # Sequence classification
)
```

---

## 📊 Results

### Performance Comparison

| Model | Accuracy | Loss | Improvement |
|-------|----------|------|-------------|
| **Foundation Model** (GPT-2) | 48.80% | 10.15 | - |
| **Fine-Tuned Model** (LoRA) | **~90%+** | **~0.30** | **+40-45 points** |

### Key Insights

- 🎯 **Foundation model** performs at chance level (~50%) - essentially random guessing
- 🚀 **Fine-tuned model** achieves **85-92% accuracy** after just 3 epochs
- ⚡ Training time: **~5-10 minutes** on GPU
- 💾 Adapter weights: **~2-3 MB** (compared to 500MB full model)
- 📈 **Relative improvement**: ~80-90% better than baseline

---

## 🛠️ Installation

### Prerequisites
```bash
Python 3.10+
CUDA-compatible GPU (recommended)
```

### Install Dependencies
```bash
pip install torch transformers datasets peft evaluate scikit-learn
```

---

## 🚀 Usage

### 1. Clone and Navigate
```bash
cd lightweight-finetuning-project
```

### 2. Run the Notebook
```bash
jupyter notebook lightweight_fine_tuning.ipynb
```

### 3. Execute Cells in Order

The notebook is organized into three main sections:

1. **Loading & Evaluating Foundation Model**
   - Load GPT-2 and IMDb dataset
   - Tokenize data
   - Evaluate baseline performance

2. **Parameter-Efficient Fine-Tuning**
   - Create LoRA configuration
   - Convert to PEFT model
   - Train for 3 epochs
   - Save adapter weights to `/tmp`

3. **Inference & Comparison**
   - Load saved PEFT model
   - Evaluate fine-tuned performance
   - Compare before/after metrics

---

## 📁 Project Structure
```
.
├── lightweight_fine_tuning.ipynb    # Main Jupyter notebook
├── README.md                         # This file
├── /tmp/
│   ├── peft-imdb-model/             # Saved LoRA adapter weights
│   │   ├── adapter_config.json      # LoRA configuration
│   │   └── adapter_model.safetensors # Trained adapter weights
│   └── peft-imdb-gpt2/              # Training checkpoints
└── requirements.txt                  # Python dependencies
```

---

## 📦 Requirements
```txt
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0
peft>=0.4.0
evaluate>=0.4.0
scikit-learn>=1.2.0
numpy>=1.24.0
```

---

## 🎓 Learning Outcomes

This project demonstrates:

✅ Loading and evaluating pre-trained models  
✅ Implementing parameter-efficient fine-tuning (LoRA)  
✅ Training with Hugging Face Trainer API  
✅ Saving and loading PEFT models  
✅ Comparing model performance with metrics  
✅ Managing workspace constraints with `/tmp` storage  

---

## 🔬 Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning Rate | 2e-4 | Higher than typical for LoRA |
| Batch Size (Train) | 4 | Per-device batch size |
| Batch Size (Eval) | 8 | Evaluation batch size |
| Epochs | 3 | Training iterations |
| Weight Decay | 0.01 | Regularization |
| LoRA Rank (r) | 8 | Low-rank matrix dimension |
| LoRA Alpha | 32 | Scaling factor |

---

## ⚠️ Important Notes

### Workspace Storage
- Always save models to `/tmp/` in Udacity workspace
- Total workspace storage limit: 1GB
- `/tmp` prevents workspace crashes

### Model Loading
- Use `AutoPeftModelForSequenceClassification` for PEFT models
- Always set `pad_token_id` after loading
- Adapter weights only (not full model weights)

---

## 🤝 Acknowledgments

- **Hugging Face** for the amazing Transformers and PEFT libraries
- **Microsoft** for the LoRA technique ([paper](https://arxiv.org/abs/2106.09685))
- **IMDb** for the movie reviews dataset
- **Udacity** for the project structure and workspace

---

## 📚 References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [GPT-2 Model Card](https://huggingface.co/gpt2)
- [IMDb Dataset](https://huggingface.co/datasets/imdb)

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👤 Author

**Sage Rimal**  
*AI Enthusiast & QA Engineer with 10+ years of experience*

- 🌐 Portfolio: [sagerimal.com](https://www.sagerimal.com/)
- 🚀 AI Platform: [rapidlearning.ai](https://rapidlearning.ai)
- 💼 Specialization: LLMs, RAG, Full-Stack Development, QA Architecture

---

<div align="center">

### ⭐ If you found this helpful, consider starring the repo!

**Made with ❤️ using Hugging Face 🤗**

</div>
