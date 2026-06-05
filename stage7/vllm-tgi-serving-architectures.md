---
title: "7A — vLLM, TGI, and Serving Architectures"
description: How to serve LLMs in production — vLLM vs TGI vs llama.cpp, architecture decisions, and inference server internals
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, inference, serving, vllm, tgi, llama-cpp, architecture]
---

# 7A — vLLM, TGI, and Serving Architectures

**Module:** stage7/vllm-tgi-serving-architectures.md  
**Goal:** Understand how to serve LLMs in production — from single-node inference to distributed serving clusters.  
**Prerequisites:** stage5/production-deployment.md, stage6/observability.md

---

## 1. Why LLM Serving Is Different

Traditional ML model serving: load model → predict → return. Simple.

LLM serving is different:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM SERVING CHALLENGES │
│                                                             │
│ 1. KV CACHE — attention states cached per request          │
│     → Memory grows with concurrent requests                │
│ → Must be managed carefully to avoid OOM              │
│                                                             │
│  2. AUTOREGRESSIVE GENERATION — token-by-token              │
│     → Can't batch across different request lengths         │
│     → Prefill phase (prompt) vs decode phase (generation) │
│                                                             │
│  3. VARIABLE OUTPUT LENGTH — requests have different │
│     → Long and short requests compete for resources │
│                                                             │
│  4. QUANTIZATION SENSITIVITY — lower precision = less RAM  │
│     → Must balance quality vs throughput                   │
└─────────────────────────────────────────────────────────────┘
```

Standard TF Serving or TorchServe can't handle these well. LLM-specific servers were built to solve them.

---

## 2. The Serving Stack

```
┌─────────────────────────────────────────────────────────────┐
│ LLM SERVING STACK                                           │
│                                                             │
│  TOP:     Your Application (LangChain, FastAPI, etc.)       │
│           ↑ REST/gRPC                                      │
│  MIDDLE:  Inference Server (vLLM, TGI, llama.cpp server)   │
│           ↑ Hugging Face TGI protocol │
│  BOTTOM:  Model Weights + GPU Memory │
└─────────────────────────────────────────────────────────────┘
```

Three main inference servers:

| Server | Best For | Strengths | Weaknesses |
|--------|----------|-----------|-----------|
| **vLLM** | High-throughput production | PagedAttention, best throughput | NVIDIA only |
| **TGI** | Hugging Face models | Easy deployment, many features | Lower throughput than vLLM |
| **llama.cpp server** | CPU/local dev | No GPU needed, GGUF support | Low throughput, no batching |

---

## 3. vLLM — High-Throughput Inference

vLLM uses **PagedAttention** — virtual memory management for KV cache:

```bash
# Install vLLM
pip install vllm

# Serve a model
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --host0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.9
```

```python
# Client usage
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"  # Local server, no auth
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "Explain Kubernetes PodDisruptionBudget."}]
)
print(response.choices[0].message.content)
```

**Key vLLM concepts:**

```bash
# Key flags
--tensor-parallel-size N # Split across N GPUs
--gpu-memory-utilization 0.9 # Use90% of GPU memory
--max-num-batched-tokens     # Max tokens in a batch
--max-num-seqs               # Max concurrent sequences
--enforce-eager              # Disable CUDA graph (debugging)
```

---

## 4. Hugging Face Text Generation Inference (TGI)

TGI is designed for Hugging Face models:

```bash
# Using Docker
docker run -d \
    --gpus all \
    -p 8080:80 \
    -v $PWD/data:/data \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --quantize quip4 \
    --max-batch-prefill-tokens 4096
```

```bash
# Using hg tgi CLI
text-generation-launcher \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --num-shard 2 \
    --quantize quip4
```

**TGI features:**
- Automatic batching (dynamic batching)
- AWQ/GPTQ/EXL2 quantization support
- Flash Attention 2
- Speculative decoding
- Beam search

---

## 5. llama.cpp Server

For CPU-only or lightweight serving:

```bash
# Download quantized model (Q4_K_M)
huggingface-cli download \
    TheBloke/Llama-3.1-8B-Instruct-GGUF \
    llama-3.1-8b-instruct-q4_k_m.gguf \
    --local-dir ./models

# Run server
./llama-server \
    -m ./models/llama-3.1-8b-instruct-q4_k_m.gguf \
    -c 4096 \
    --host 0.0.0.0 \
    --port 8080
```

```python
# OpenAI-compatible API
client = OpenAI(base_url="http://localhost:8080", api_key="dummy")
response = client.chat.completions.create(
    model="llama-3.1-8b-instruct-q4_k_m",
    messages=[{"role": "user", "content": "Hello"}]
)
```

---

## 6. Distributed Serving Architecture

For large models that don't fit on one GPU:

```
┌─────────────────────────────────────────────────────────────┐
│ TENSOR PARALLEL ARCHITECTURE                                │
│                                                             │
│  GPU 0          GPU 1 GPU 2          GPU 3        │
│  [Layer0-7]   [Layer 8-15]  [Layer 16-23]  [Layer 24-31] │
│ ↓ ↓             ↓              ↓        │
│       └────────────── ALLREDUCE ─────────────────┘         │
│                                                             │
│  Each GPU holds a shard of every layer                      │
│  Communication: NCCL all-reduce after each transformer block│
└─────────────────────────────────────────────────────────────┘
```

```bash
# vLLM tensor parallelism across 4 GPUs
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.85
```

**Pipeline parallelism** (different approach):

```bash
# Different layers on different nodes
# Node 0: layers 0-15
# Node 1: layers 16-31
# Communication: pipeline between nodes
```

---

## 7. Choosing a Serving Architecture

| Model Size | GPUs Available | Recommended Setup |
|-----------|---------------|-------------------|
| < 7B | 1 × A10G/T4 | vLLM single-GPU |
| 7B | 1 × A100/V100 | vLLM single-GPU |
| 13B | 1 × A100 | vLLM with tensor parallel |
| 34B+ | 2+ × A100 | vLLM TP=2+ |
| 70B+ | 4+ × A100 | vLLM TP=4+ |
| Any | CPU only | llama.cpp server |
| Any | Mac M-series | llama.cpp with Metal support |

---

## Exercises

### Exercise 1: Local vLLM Deployment

Deploy a quantized Llama model using vLLM on your machine. Benchmark throughput (tokens/second) vs a baseline OpenAI API call.

### Exercise 2: Tensor Parallelism

Deploy a 13B model with tensor parallelism across 2 GPUs. Measure the throughput difference vs single GPU.

### Exercise 3: Serving Architecture Decision

A startup needs to serve a70B model to 10,000 daily users. They have 4 × A100s. Design the serving architecture.

---

## Next Step

Continue to [quantization-for-production.md](./quantization-for-production.md) — making models smaller and faster without losing quality.
