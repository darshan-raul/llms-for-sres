---
title: "1F — Inference Cost Models"
description: Tokens/second, memory bandwidth, throughput vs latency — the economics and mechanics of serving LLMs
author: darshan
created: 2026-06-05
tags: [stage-1, llm, inference, throughput, latency, cost-model, serving]
---

# 1F — Inference Cost Models

**Module:** stage1/inference-cost-models.md  
**Goal:** Understand the economics and mechanics of LLM inference — cost per token, latency factors, and how to estimate resource requirements.  
**Prerequisites:** stage1/next-token-prediction.md, stage1/quantization.md

---

## 1. The Two Dimensions of Inference

LLM inference has two distinct performance dimensions that are often in tension:

| Dimension | Measures | Unit | DevOps Equivalent |
|-----------|---------|------|------------------|
| **Latency** | Time to first token (TTFT) | seconds | Time to first byte (TTFB) |
| **Throughput** | Tokens generated per second | tokens/sec | Requests per second (RPS) |

```
┌─────────────────────────────────────────────────────────────┐
│ User sends prompt                                           │
│                              ↓ TTFT (Time To First Token)   │
│   "The Kubernetes cluster..."                               │
│                              ↓                               │
│   "is running 47 pods..."  ← first token generated          │
│                              ↓                               │
│   Full response generated...  ↓ TPOT                        │
│                               (Time Per Output Token)        │
│                                                              │
│   Total latency = TTFT + (TPOT × num_output_tokens)         │
└─────────────────────────────────────────────────────────────┘
```

**Low latency** matters for interactive applications (chat). **High throughput** matters for batch processing (summarizing 10,000 documents).

---

## 2. Why LLM Inference Is Expensive

LLM inference is computationally expensive for one key reason: **the autoregressive generation loop**.

```python
# Each generated token requires a full forward pass
for each output_token:
    logits = model.forward(input_tokens + generated_so_far)
    next_token = sample(logits)
    generated.append(next_token)
```

If you generate 500 tokens, you run 500 forward passes — each processing the entire context. This is fundamentally different from a traditional API call that does one computation and returns.

**The math:**
```
Model forward pass for 1,000-token context on 70B model:
  ~10^10 floating point operations (10 TFLOPs)

Generate 500 tokens:
  500 × 10 TFLOPs = 5,000 TFLOPs total

vs processing a 1,000-token request once in a traditional API:
  10 TFLOPs — 500x less work
```

---

## 3. Memory Bandwidth: The Actual Bottleneck

For most inference scenarios, the bottleneck is **memory bandwidth**, not compute.

```
Memory bandwidth = how fast you can read model weights from memory

Model weights (70B, float16): 140 GB
Memory bandwidth of A100 GPU: 2 TB/s (HBM)
Time to read full model weights: 140 GB / 2 TB/s = 0.07 seconds

If each forward pass needs to read all weights:
  At 2 TB/s, you can do ~14 forward passes per second
  That's the ceiling — compute is fast, memory access is slow
```

This is why quantization helps so much: smaller weights = less memory to read = more forward passes per second.

```
float16 70B: 140 GB → 14 passes/sec at 2 TB/s bandwidth
int8    70B:  70 GB → 28 passes/sec at 2 TB/s bandwidth
int4    70B:  35 GB → 57 passes/sec at 2 TB/s bandwidth
```

---

## 4. Key Factors Affecting Inference Performance

### Model Size
Larger models = more weights = more memory reads = slower per-token inference.

```
Llama 3 8B:  ~15 tokens/sec on RTX 4090 (24GB)
Llama 3 70B: ~3-5 tokens/sec on A100 (80GB)
Llama 3 405B: ~1-2 tokens/sec on 8xH100
```

### Batch Size
Batching multiple requests lets the GPU do more work per memory read.

```
Single request:  3 tokens/sec
Batch of 32:   50 tokens/sec (amortizes memory reads)
```

vLLM's **PagedAttention** dramatically improves effective batch utilization by sharing the KV cache across requests in a batch.

### Context Length
Longer contexts = larger KV cache = more memory bandwidth used per token.

```
1K context:  baseline throughput
4K context: 10-20% slower
32K context: 40-50% slower
128K context: 70-80% slower
```

### Quantization
As shown above: smaller weights = less memory bandwidth = higher throughput.

### Hardware
| GPU | Memory Bandwidth | Relative Throughput |
|-----|-----------------|---------------------|
| RTX 4090 | 1 TB/s | 1x baseline |
| A100 80GB | 2 TB/s | ~2x RTX 4090 |
| H100 SXM | 3.35 TB/s | ~3x RTX 4090 |

---

## 5. Cost Estimation: API Models

For API-based models, cost is straightforward:

```
Cost = (input_tokens × input_rate) + (output_tokens × output_rate)

Example: GPT-4o
  Input:  $5.00 / 1M tokens
  Output: $15.00 / 1M tokens

  1000 requests × (500 input + 200 output) = 500K input + 200K output
  Cost: 0.5 × $5.00 + 0.2 × $15.00 = $2.50 + $3.00 = $5.50
```

**Key insight:** Output tokens are 3x more expensive than input tokens on GPT-4o. Longer responses cost more.

---

## 6. Cost Estimation: Self-Hosted Models

For self-hosted, cost is infrastructure-based:

```
Monthly cost components:
  GPU rental: ~$2-3/hr for A100 80GB (cloud spot: $1-2/hr)
  Instance:  ~$0.50/hr (m5.2xlarge for orchestration)
  Egress:    ~$0.09/GB

Break-even with API:
  GPT-4o at $5/$15 per 1M tokens
  If you're generating 500 tokens/output at 3x input rate:
    Effective: $5 + (0.5 × $15) = $12.50 per 1M tokens output

  Self-hosted A100 processes ~50 tokens/sec at full utilization
  50 tokens/sec × 3600 sec/hr = 180K tokens/hr per $2-3
  That's $0.01-0.02 per 1M tokens output — dramatically cheaper
```

**The catch:** You need sustained high utilization to beat API pricing. A self-hosted GPU at 5% utilization costs the same as at 100% utilization. APIs scale to zero.

---

## 7. Latency Budget: Where Time Goes

When you measure end-to-end latency, here's where time is spent:

```
┌──────────────────────────────────────────────────────────┐
│ Prompt processing (TTFT):                                │
│   Tokenization + embedding lookup + first forward pass  │
│   Scales with input length, not output length           │
│                                                          │
│ Token generation loop:                                   │
│   Each token: forward pass + sampling                   │
│   Scales with output length                             │
│                                                          │
│ Total = prompt_processing + (output_tokens × time_per_token)│
└──────────────────────────────────────────────────────────┘
```

**Optimization insight:** Reduce TTFT by using faster tokenizers (some tokenizers are 10x faster than others). Reduce output latency by batching and using quantization.

---

## 8. The DevOps Mental Bridge

| Inference Concept | DevOps Equivalent |
|-----------------|------------------|
| TTFT (Time To First Token) | Time to first byte (TTFB) |
| TPOT (Time Per Output Token) | Processing time per item |
| Memory bandwidth bottleneck | I/O bound, not CPU bound |
| Batching | Request coalescing / batch jobs |
| KV cache | Response cache / connection pooling |
| Context length effect on latency | Request size vs latency curve |
| Quantization | Compression — trade size for quality |
| Self-hosted vs API | Self-managed vs managed service |

---

## Exercises

### Exercise 1: Cost Comparison

You have 1 million requests, each with 200 input tokens and generating 150 output tokens.

Compare the cost on:
1. GPT-4o ($5/$15 per 1M tokens)
2. Self-hosted Llama 3 70B on A100 spot (~$1.50/hr, ~50 tok/sec)

For option 2, assume 100% GPU utilization and calculate cost per 1M output tokens.

### Exercise 2: Latency Breakdown

A request with 1000 input tokens generates 200 output tokens. TTFT is 2 seconds. TPOT is 100ms.

What's the total end-to-end latency?

### Exercise 3: Bottleneck Identification

Your inference server is processing 5 tokens/second on a 70B model. A colleague suggests:
1. "Switch from int8 to float16 — it'll be more accurate."
2. "Add more requests to the batch — the GPU isn't fully utilized."

Which suggestion addresses the actual bottleneck?

---

## Next Step

Stage 1 complete. Move to [stage2/README.md](../stage2/README.md) to start Stage 2 — Prompt Engineering.
