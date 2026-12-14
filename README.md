# TinyShakespeare GPT From Scratch

Decoder-only Transformer language model implemented from scratch in PyTorch and trained on the TinyShakespeare dataset,featuring a custom byte-level BPE tokenizer,KV-cache inference optimization,and systematic architectural ablation experiments.

---

## Overview
* **Objective:** Build and evaluate an autoregressive character/subword language model from first principles
* **Tokenizer:** Custom byte-level Byte Pair Encoding (BPE) tokenizer (`vocab_size=1024`)
* **Architecture:** Causal self-attention Transformer blocks with configurable depth,heads,and embedding dimensions (`S`,`M`,`L` scaling configs and `A1`–`A5` ablations)
* **Inference Optimization:** Key-Value (KV) caching achieving a 1.26x generation speedup on CUDA (315.1 tok/s vs. 251.0 tok/s uncached)

---

## Tech Stack
* **Language:** Python 3.x
* **Deep Learning:** PyTorch (CUDA)
* **Data & Visualization:** NumPy,Matplotlib

---

## Project Architecture
* `tokenizer.py` - Byte-level BPE tokenizer training,encoding,and decoding logic
* `model.py` - GPT configuration (`GPTConfig`),causal self-attention (`CausalSelfAttentionK`),MLP,Transformer blocks,and full GPT architecture
* `bigram.py` - Baseline bigram language model for loss and perplexity comparison
* `train.py` - Training loop,learning rate scheduling,validation evaluation,and checkpointing across model sizes and ablation runs
* `generate.py` - Autoregressive text generation script with KV-cache benchmarking
* `runs/` - Saved model checkpoints,training logs,and loss curves
* `ai_disclosure.md` - Documentation of AI assistance during development

---

## Getting Started

1.Clone the repository:
```bash
git clone <repo-url>
cd <repo-folder>
```

2.Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3.Install PyTorch and required packages:
```bash
pip install torch numpy matplotlib
```

4.Train the baseline or Transformer model:
```bash
python bigram.py
python train.py
```

5.Generate Shakespeare-style text and run KV-cache speed benchmarks:
```bash
python generate.py
```

---

## Benchmarks & Experiments
* **Model Scaling:** Evaluated Small (`S`),Medium (`M`),and Large (`L`) configurations against the bigram baseline
* **Ablation Studies (`A1`–`A5`):** Tested the impact of layer normalization,residual connections,attention head counts,context length,and positional embeddings
* **KV-Cache Throughput:** Increased autoregressive decoding speed on GPU from 251.0 tokens/sec to 315.1 tokens/sec
