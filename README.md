# ⚡ LLM Inference Benchmark — vLLM vs HuggingFace Transformers

A hands-on performance comparison between **vLLM** and **HuggingFace Transformers** for LLM inference, benchmarked on Google Colab with a T4 GPU.

---

## 🏁 Results

| Framework | Time (10 requests, 20 tokens each) | Speedup |
|---|---|---|
| 🐢 HuggingFace Transformers | **9.00 seconds** | baseline |
| ⚡ vLLM | **1.41 seconds** | **6.4× faster** |

> Model: `facebook/opt-125m` · Hardware: NVIDIA T4 GPU · Batch size: 10 identical prompts

---

## 🧠 What This Benchmark Covers

### KV Cache
Every Transformer layer computes **Key** and **Value** matrices for each token during attention. Without caching, these are recomputed from scratch for every new token generated — a massive waste. KV Cache stores them in GPU VRAM so only the *new* token needs fresh computation. vLLM implements this via **PagedAttention**, inspired by OS virtual memory paging, eliminating fragmentation and wasted VRAM.

### Prefill vs Decode
LLM generation has two fundamentally different phases:

- **Prefill** — processes the entire input prompt in parallel. GPU utilization is high. KV Cache is built here.
- **Decode** — generates output one token at a time, sequentially. GPU sits mostly idle between tokens — this is the bottleneck.

vLLM optimizes the Decode phase by keeping the GPU saturated through **Continuous Batching**.

### Static vs Continuous Batching
- **Static Batching** (Transformers): waits for all requests in a batch to finish before accepting new ones. If one request is slow, everyone waits.
- **Continuous Batching** (vLLM): completed requests are immediately replaced with new ones. The GPU is never idle.

---

## 📁 Notebook Structure

```
LLM_Inference_Benchmark_vLLM_vs_HuggingFace_Transformers.ipynb
│
├── 📦 Install Dependencies
│   └── pip install vllm transformers torch
│
├── 🤗 HuggingFace Transformers (Static Batching)
│   ├── Load facebook/opt-125m
│   ├── Tokenize 10 prompts with padding
│   ├── model.generate() → Static Batch
│   └── ⏱ Time: 9.00 seconds
│
├── 🧹 Clean GPU Memory
│   └── del model · gc.collect() · torch.cuda.empty_cache()
│
└── ⚡ vLLM (Continuous Batching + PagedAttention)
    ├── LLM(model, enforce_eager=True)
    ├── SamplingParams(max_tokens=20)
    ├── llm.generate() → Continuous Batch
    └── ⏱ Time: 1.41 seconds
```

---

## 🚀 Run It Yourself

### Requirements
- Google Colab with **T4 GPU** (Runtime → Change runtime type → T4 GPU)
- Python 3.10+

### Setup
```bash
pip install vllm transformers torch
```

### Quick Start
```python
# vLLM — fast inference
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m", enforce_eager=True)
outputs = llm.generate(
    ["Hello, my name is"] * 10,
    SamplingParams(max_tokens=20)
)
```

```python
# Transformers — baseline
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
inputs = tokenizer(["Hello, my name is"] * 10, return_tensors="pt", padding=True)
model.generate(**inputs, max_new_tokens=20)
```

> ⚠️ **Important:** Run Transformers and vLLM in separate sessions or clean GPU memory between them to avoid CUDA initialization conflicts.

---

## 🔍 Key vLLM Optimizations (Observed in Logs)

| Feature | Description |
|---|---|
| `PagedAttention` | Non-contiguous KV Cache blocks, no VRAM waste |
| `Continuous Batching` | New requests fill slots as old ones finish |
| `Chunked Prefill` | Prefill split into chunks of 8192 tokens max |
| `Prefix Caching` | Shared prompt prefixes computed only once |
| `Async Scheduling` | CPU prepares next batch while GPU generates |
| `CUDA Graphs` | GPU ops pre-recorded for common batch sizes |

---

## 📚 Further Reading

- [vLLM Paper — Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [vLLM Documentation](https://docs.vllm.ai)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [facebook/opt-125m on HuggingFace](https://huggingface.co/facebook/opt-125m)

---

## 👩‍💻 Author

**Jana Ashraf** · Generative AI Engineer  
Specializing in LLM fine-tuning, agentic systems, and AI infrastructure.

[![HuggingFace](https://img.shields.io/badge/HuggingFace-jana--ashraf--ai-yellow?logo=huggingface)](https://huggingface.co/jana-ashraf-ai)
