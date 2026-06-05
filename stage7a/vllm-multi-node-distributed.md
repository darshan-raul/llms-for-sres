---
title: "7A-5 — vLLM Multi-Node and Distributed Serving"
description: Scaling vLLM across multiple GPUs and nodes — tensor parallelism, pipeline parallelism, and distributed serving architectures
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, distributed-serving, tensor-parallelism, pipeline-parallelism, multi-node, deepspeed]
---

# 7A-5 — vLLM Multi-Node and Distributed Serving

**Module:** stage7a/vllm-multi-node-distributed.md  
**Goal:** Scale vLLM across multiple GPUs and nodes — tensor parallelism, pipeline parallelism, and the architecture for serving 70B+ parameter models in production.  
**Prerequisites:** stage7a/vllm-speculative-decoding.md

---

## 1. Why Single-GPU Serving Has Limits

```
┌─────────────────────────────────────────────────────────────┐
│ SINGLE-GPU LIMITS                                           │
│                                                             │
│  Model Size → GPU Memory Required (FP16):                  │
│  ┌───────────────┬───────────────────┬─────────────────┐ │
│  │ 7B parameters │ ~14 GB weights    │ 1 × A100 (80GB) │ │
│  │ 13B          │ ~26 GB            │ 1 × A100 (80GB) │ │
│  │ 70B          │ ~140 GB           │ 2 × A100 (160GB) │ │
│  │ 405B         │ ~810 GB           │ 11 × A100 (880GB)│ │
│  └───────────────┴───────────────────┴─────────────────┘ │
│                                                             │
│  Beyond 70B: need multi-GPU or multi-node setup            │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Tensor Parallelism (TP)

Tensor parallelism splits each **layer's weights** across GPUs. All GPUs work on the same layer simultaneously.

```
┌─────────────────────────────────────────────────────────────┐
│ TENSOR PARALLELISM — COLUMN + ROW SPLIT                    │
│                                                             │
│  Attention Layer Weights:                                    │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ W_q  W_k  W_v  W_o (weight matrices)              │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  With TP=2:                                                │
│  ┌────────────────────┬────────────────────┐             │
│  │ GPU 0              │ GPU 1               │             │
│  │ W_q[:, :hidden/2] │ W_q[:, hidden/2:]  │             │
│  │ W_k[:, :hidden/2] │ W_k[:, hidden/2:]  │             │
│  │ W_v[:, :hidden/2] │ W_v[:, hidden/2:]  │             │
│  │ W_o[:hidden/2, :] │ W_o[hidden/2:, :]   │             │
│  └────────────────────┴────────────────────┘             │
│                                                             │
│  Forward pass: each GPU computes partial results            │
│  All-reduce: combine results across GPUs                   │
│                                                             │
│  Communication: AllReduce after every attention + FFN layer│
│  Bandwidth critical — need NVLink between GPUs             │
└─────────────────────────────────────────────────────────────┘
```

```bash
# vLLM tensor parallelism — 2 GPUs on same node
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 2

# vLLM tensor parallelism — 4 GPUs across nodes
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 1
```

```python
# Multi-node tensor parallelism
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,     # 4 GPUs total
    pipeline_parallel_size=1,   # No pipeline parallelism
    # For multi-node: specify master address
    # torch_distributed_backend_args="nccl://192.168.1.10:29500"
)
```

---

## 3. Pipeline Parallelism (PP)

Pipeline parallelism splits **layers** across GPUs. GPU 0 holds layers 0-31, GPU 1 holds layers 32-63, etc.

```
┌─────────────────────────────────────────────────────────────┐
│ PIPELINE PARALLELISM — LAYER SPLIT                         │
│                                                             │
│  Llama-2-70B (80 layers):                                   │
│  ┌─────────────┬─────────────┬─────────────┬─────────────┐ │
│  │ GPU 0       │ GPU 1       │ GPU 2       │ GPU 3       │ │
│  │ Layers 0-19 │ Layers 20-39│ Layers 40-59│ Layers 60-79│ │
│  │ (forward    │             │             │             │ │
│  │  first)     │             │             │             │ │
│  │ ←←←←←←←←←←←←│←←←←←←←←←←←←←│←←←←←←←←←←←←←←│             │ │
│  │             │             │             │             │ │
│  │ →→→→→→→→→→→→│→→→→→→→→→→→→→│→→→→→→→→→→→→→→│             │ │
│  │ (backward   │             │             │             │ │
│  │  second)     │             │             │             │ │
│  └─────────────┴─────────────┴─────────────┴─────────────┘ │
│                                                             │
│  Problem: Pipeline bubbles (idle time when work uneven)    │
│  Solution: Micro-batching, PP=4+ with care                 │
│                                                             │
│  Communication: P2P only (neighbor GPUs) — no all-reduce   │
│  Bandwidth less critical — works over Ethernet             │
└─────────────────────────────────────────────────────────────┘
```

```bash
# Pipeline parallelism alone (for multi-node over Ethernet)
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --pipeline-parallel-size 4

# Hybrid: TP=2 + PP=2 (4 GPUs total)
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 2
```

---

## 4. Comparing Parallelism Strategies

```
┌─────────────────────────────────────────────────────────────┐
│ TP vs PP vs HYBRID — WHICH TO USE                          │
│                                                             │
│  TENSOR PARALLELISM (TP):                                  │
│  ✅ Best for single-node multi-GPU (NVLink)               │
│  ✅ Low latency (no pipeline bubbles if TP is power of 2)│
│  ❌ Requires NCCL + NVLink (not over Ethernet)            │
│  ❌ Communication heavy (all-reduce per layer)             │
│  Use when: All GPUs on same node, need low latency        │
│                                                             │
│  PIPELINE PARALLELISM (PP):                                 │
│  ✅ Works over Ethernet (P2P communication)                │
│  ✅ Lower communication overhead per layer                │
│  ❌ Pipeline bubbles cause throughput loss (~20-30%)      │
│  ❌ Higher latency (sequential layer processing)          │
│  Use when: Multi-node, limited interconnect bandwidth     │
│                                                             │
│  HYBRID TP+PP:                                              │
│  ✅ Best for large models across multiple nodes           │
│  Example: TP=4 + PP=2 = 8 GPUs (TP within node, PP across)│
│  TP=2 + PP=4 = 8 GPUs (PP across nodes, TP within)         │
│                                                             │
│  RECOMMENDATION:                                            │
│  8 × A100 80GB: TP=8 (if same node) or TP=4+PP=2         │
│  16 × A100 across 2 nodes: TP=4 + PP=4                    │
│  64 × A100 across 8 nodes: TP=4 + PP=16                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Multi-Node Configuration

```bash
# Environment setup for multi-node
export MASTER_ADDR=192.168.1.10
export MASTER_PORT=29500
export NNODES=2                # Number of nodes
export NODE_RANK=0             # 0 for first node, 1 for second
export GPUS_PER_NODE=4         # GPUs per node

# On node 0:
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 2 \
    --nnodes 2 \
    --node-rank 0

# On node 1:
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 2 \
    --nnodes 2 \
    --node-rank 1
```

```python
# vLLM distributed serving in Python
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
    # Distributed communication
    trust_remote_code=True,
    # Memory optimization for multi-node
    gpu_memory_utilization=0.88,
    max_model_len=4096,  # Lower context to save memory
)
```

---

## 6. Distributed Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ vLLM DISTRIBUTED ARCHITECTURE                               │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                  API Server                          │   │
│  │            (receives requests)                       │   │
│  └─────────────────────┬───────────────────────────────┘   │
│                        │                                    │
│  ┌─────────────────────▼───────────────────────────────┐   │
│  │            Scheduler (rank 0)                         │   │
│  │  - Decides batch composition                         │   │
│  │  - Manages sequence lifecycle                        │   │
│  │  - Coordinates all ranks                             │   │
│  └──────────┬───────────────────────────┬────────────────┘   │
│             │                           │                     │
│  ┌──────────▼──────────┐  ┌────────────▼─────────────────┐   │
│  │  Tensor Parallel    │  │  Tensor Parallel            │   │
│  │  Group 0 (GPU 0,1)  │  │  Group 1 (GPU 2,3)          │   │
│  │  Layers 0-39        │  │  Layers 40-79               │   │
│  │  [PP Stage 0]       │  │  [PP Stage 1]               │   │
│  │                      │  │                             │   │
│  │  GPU0  GPU1          │  │  GPU2  GPU3                  │   │
│  │   ↕     ↕            │  │   ↕     ↕                   │   │
│  │  AllReduce          │  │  AllReduce                  │   │
│  │  (NVLink)           │  │  (NVLink)                   │   │
│  └──────────────────────┘  └─────────────────────────────┘   │
│             │                           │                     │
│             └───────── P2P ─────────────┘                     │
│                    (over IB/Ethernet)                         │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: TP Scaling Benchmark

Benchmark a 70B model with TP=1, TP=2, TP=4, TP=8. Measure throughput, latency, and memory per GPU. At what TP size do you hit communication overhead?

### Exercise 2: Multi-Node Setup

Set up vLLM across 2 nodes with 4 GPUs each. Configure TP=4 + PP=2. Measure throughput vs single-node TP=8.

### Exercise 3: Hybrid PP+TP Selection

For a 405B model on 16 GPUs (4 nodes × 4 GPUs): design the optimal TP/PP split. Justify your choice based on communication patterns.

---

## Next Step

Continue to [vllm-operator-k8s-integration.md](./vllm-operator-k8s-integration.md) — the vLLM Kubernetes Operator, custom resources, and GitOps-style deployment.
