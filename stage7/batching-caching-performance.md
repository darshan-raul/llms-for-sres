---
title: "7C — Batching, Caching, and Performance Optimization"
description: Inference performance — continuous batching, KV cache management, prefix caching, and throughput optimization
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, inference, batching, kv-cache, prefix-caching, throughput, performance]
---

# 7C — Batching, Caching, and Performance Optimization

**Module:** stage7/batching-caching-performance.md  
**Goal:** Maximize LLM inference throughput — batching strategies, KV cache optimization, and prefix caching.  
**Prerequisites:** stage7/vllm-tgi-serving-architectures.md

---

## 1. The Batching Problem

LLMs generate tokens autoregressively — one at a time. This creates a batching challenge:

```
┌─────────────────────────────────────────────────────────────┐
│ STATIC BATCHING FAILS FOR LLMs                               │
│                                                             │
│  Request A: "What is K8s?" → generates 10 tokens    │
│  Request B: "Explain the entire    → generates 500 tokens   │
│             Kubernetes architecture..." │
│                                                             │
│  With static batching:                                      │
│  → Wait for ALL requests to finish before returning │
│  → Request A waits 490 extra tokens for B to finish         │
│  → Terrible latency for short requests │
└─────────────────────────────────────────────────────────────┘
```

Static batching is useless for LLMs. We need dynamic approaches.

---

## 2. Continuous Batching (Iteration-Level Scheduling)

vLLM pioneered continuous batching — new tokens are added to the batch as soon as any sequence finishes:

```
┌─────────────────────────────────────────────────────────────┐
│ CONTINUOUS BATCHING                                          │
│                                                             │
│  Time t1: [ReqA is running] [ReqB is running]               │
│  Time t2: [ReqA DONE] [ReqB is running] → return A, add ReqC│
│  Time t3: [ReqC is running] [ReqB is running]               │
│  Time t4: [ReqC DONE] [ReqB is running] → return C, add ReqD│
│  ...                                                        │
│                                                             │
│  Short requests don't wait for long ones. │
│  GPU utilization stays high as new requests fill gaps.     │
└─────────────────────────────────────────────────────────────┘
```

```bash
# vLLM continuous batching (default behavior)
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 64
```

---

## 3. Prefill vs Decode Batching

LLM inference has two phases with different characteristics:

```
┌─────────────────────────────────────────────────────────────┐
│ PREFILL vs DECODE PHASES                                     │
│                                                             │
│  PREFILL (prompt processing): │
│  → Process entire prompt at once                           │
│  → Highly parallel, compute-bound │
│  → Batching helps a lot                                    │
│                                                             │
│  DECODE (token generation):                                 │
│  → Generate one token at a time                            │
│  → Memory-bound (accessing KV cache) │
│  → Batching helps less │
│                                                             │
│  vLLM separates these into different batching strategies   │
└─────────────────────────────────────────────────────────────┘
```

```python
# vLLM: separate prefill and decode scheduling
# (configured automatically, but good to understand)
config = {
    "prefill_batch_size": 32,    # How many prompts per prefill
    "max_num_decode_tokens": 4096  # Max tokens in decode phase
}
```

---

## 4. KV Cache Management

The KV cache stores attention keys/values for each token. It's the memory bottleneck:

```
┌─────────────────────────────────────────────────────────────┐
│ KV CACHE ANATOMY │
│                                                             │
│  For each layer L and each attention head H:               │
│  K[L,H] — matrix of keys for all tokens in sequence        │
│  V[L,H] — matrix of values for all tokens in sequence      │
│                                                             │
│  Memory per layer = 2 × seq_len × hidden_size × batch_size │
│                                                             │
│  Problem: Different sequences have different lengths        │
│  → Wasted memory when shorter sequences leave gaps         │
└─────────────────────────────────────────────────────────────┘
```

**PagedAttention (vLLM)** solves this by using virtual memory pages:

```python
# vLLM allocates KV cache in pages (blocks)
# Each block holds a fixed number of tokens
# Blocks are allocated on-demand per sequence

# This allows:
# 1. Sharing blocks between sequences with common prefixes
# 2. No memory waste from variable-length sequences
# 3. Efficient updates when sequences grow
```

---

## 5. Prefix Caching

Multiple requests often share the same system prompt or prefix:

```
┌─────────────────────────────────────────────────────────────┐
│ PREFIX CACHING │
│                                                             │
│  Request 1: "System: You are K8s assistant\nUser: Explain PDB"│
│  Request 2: "System: You are K8s assistant\nUser: Pod issues" │
│                                                             │
│  System prompt is identical in both requests!               │
│  → KV cache for system prompt can be shared/reused         │
│ → vLLM detects common prefix and caches it │
│  → Subsequent requests with same prefix are faster        │
└─────────────────────────────────────────────────────────────┘
```

```bash
# Enable prefix caching in vLLM
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --enable-prefix-caching
```

```python
# Manual prompt caching with hash lookup
def cached_completion(prompt_hash, prompt, **kwargs):
    cache_key = f"completion:{prompt_hash}"
    cached = redis.get(cache_key)
    if cached:
        return cached

    result = openai.chat.completions.create(prompt, **kwargs)
    redis.setex(cache_key, 3600, result)  # Cache for 1 hour
    return result
```

---

## 6. Speculative Decoding

Use a small "draft" model to predict tokens, verify with the large model:

```
┌─────────────────────────────────────────────────────────────┐
│ SPECULATIVE DECODING                                         │
│                                                             │
│  Draft model (7B): predicts 4 tokens quickly │
│  → [Pod, Disruption, Budget, is] │
│                                                             │
│  Target model (70B): verifies all 4 in one forward pass     │
│  → All correct? Accept all 4 (4x faster) │
│  → Token 3 wrong? Reject from 3, regenerate │
│                                                             │
│  Speedup: 2-4x on common generation patterns │
└─────────────────────────────────────────────────────────────┘
```

```bash
# vLLM with speculative decoding
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --use speculative decoding \
    --spec-dec-method ngram \
    --ngram-prompt-run-max-tokens 128
```

---

## 7. Performance Metrics

```python
# Key metrics to measure
metrics = {
    "throughput_tokens_per_second": total_tokens / total_time,
    "throughput_requests_per_second": total_requests / total_time,
    "prefill_throughput_tokens_per_second": prefill_tokens / prefill_time,
    "decode_throughput_tokens_per_second": decode_tokens / decode_time,
    "avg_latency_ms": sum(latencies) / len(latencies),
    "p50_latency_ms": percentile(latencies, 50),
    "p95_latency_ms": percentile(latencies, 95),
    "p99_latency_ms": percentile(latencies, 99),
    "time_to_first_token_ms": ttft_avg,
    "gpu_memory_utilization": vram_used / vram_total,
    "batch_size": avg_batch_size,
}
```

**Typical vLLM throughput (A100 80GB, Llama-3.1 8B):**

| Batch Size | Tokens/sec | Notes |
|-----------|-----------|-------|
| 1 | ~50 tok/s | High latency, low throughput |
| 8 | ~300 tok/s | Good balance |
| 64 | ~800 tok/s | High throughput |
| 256 | ~1200 tok/s | Max throughput |

---

## Exercises

### Exercise 1: Benchmark vLLM

Deploy a model with vLLM and benchmark throughput at different batch sizes. Plot tokens/sec vs batch size.

### Exercise 2: Prefix Caching Impact

Measure the latency difference between first request (cold cache) and subsequent requests (warm cache) with the same system prompt.

### Exercise 3: Speculative Decoding

Enable speculative decoding and measure the speedup on a code generation task vs standard decoding.

---

## Next Step

Continue to [local-vs-api-deployment.md](./local-vs-api-deployment.md) — choosing between self-hosted and API-based LLM deployment.
