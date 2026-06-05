---
title: "7A-3 — vLLM Batching and Scheduling Internals"
description: Deep dive into vLLM's batching engine — continuous batching, prefix caching, chunked prefill, and the scheduling algorithm
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, batching, scheduling, continuous-batching, prefix-caching, chunked-prefill]
---

# 7A-3 — vLLM Batching and Scheduling Internals

**Module:** stage7a/vllm-batching-scheduling.md  
**Goal:** Understand vLLM's batching and scheduling system — continuous batching, prefix caching, chunked prefill, and the max_num_batched_tokens configuration.  
**Prerequisites:** stage7a/vllm-architecture-pagedattention.md

---

## 1. The Batching Problem in LLM Serving

Traditional batching: wait for N requests → run them together → return all results.

Problem: LLM requests have variable length, and generation is **autoregressive** (token by token).

```
┌─────────────────────────────────────────────────────────────┐
│ STATIC BATCHING — THE PROBLEM                               │
│                                                             │
│  Batch of 3 requests at time T:                            │
│  ┌──────────────────────────────────────────────────────┐ │
│  │ Req A: 100 input tokens → 200 output tokens          │ │
│  │ Req B: 50 input tokens  → 500 output tokens          │ │
│  │ Req C: 200 input tokens → 50 output tokens           │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
│  Problem: All must wait for the LONGEST output (Req B, 500t)│
│  While waiting: Req A and Req C are DONE but blocked       │
│  GPU utilization during waiting: ~33%                       │
│  Time to first token for fast requests: delayed by slow one │
└─────────────────────────────────────────────────────────────┘
```

vLLM solves this with **continuous batching** — sequences enter and exit the batch dynamically.

---

## 2. Continuous Batching

```python
"""
Continuous batching in vLLM — sequences join/leave batch dynamically.
"""
class ContinuousBatcher:
    """
    Simulates continuous batching behavior.
    """
    def __init__(self, max_batch_size: int, max_tokens: int):
        self.max_batch_size = max_batch_size
        self.max_tokens = max_tokens  # Total GPU memory for KV cache
        self.running: list[Sequence] = []
        self.waiting: list[Sequence] = []

    def step(self) -> Batch:
        """
        One forward pass: decide who's in the batch.
        """
        # Calculate current token count
        current_tokens = sum(s.num_tokens for s in self.running)

        # Add waiting sequences while we have room
        while (self.waiting and
               len(self.running) < self.max_batch_size and
               current_tokens < self.max_tokens):
            seq = self.waiting[0]
            new_total = current_tokens + seq.num_tokens

            if new_total <= self.max_tokens:
                self.waiting.pop(0)
                self.running.append(seq)
                current_tokens = new_total
            else:
                break

        # If we're over capacity, preempt longest sequences
        while current_tokens > self.max_tokens and self.running:
            # Preempt the one with most tokens (freed KV cache)
            longest = max(self.running, key=lambda s: s.num_tokens)
            self.running.remove(longest)
            current_tokens -= longest.num_tokens
            self.waiting.insert(0, longest)  # Put back in queue

        return Batch(sequences=self.running)

    def complete_sequence(self, seq: Sequence):
        """Remove a finished sequence from the running batch."""
        if seq in self.running:
            self.running.remove(seq)

    def add_request(self, seq: Sequence):
        """New request enters the waiting queue."""
        self.waiting.append(seq)
```

---

## 3. Chunked Prefill

Prefill = processing the input prompt (expensive, parallelizable).
Decode = generating tokens one-by-one (sequential, memory-bound).

Problem: Long prompts can dominate batch time, delaying other requests.

Solution: **Chunked prefill** — process prompts in chunks, interleave with decode tokens.

```bash
# Enable chunked prefill in vLLM
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --enable-chunked-prefill \
    --max-num-batched-tokens 512  # Process prompts in 512-token chunks
```

```
┌─────────────────────────────────────────────────────────────┐
│ CHUNKED PREFILL — HOW IT WORKS                              │
│                                                             │
│  Without chunked prefill:                                   │
│  ┌──────────────────────────────────────────────────────┐ │
│  │ Prefill (1000 tokens, slow) → Decode → Done          │ │
│  └──────────────────────────────────────────────────────┘ │
│  Other requests: BLOCKED during prefill                    │
│                                                             │
│  With chunked prefill (chunk=512):                         │
│  ┌──────────────────────────────────────────────────────┐ │
│  │ Prefill chunk 1 (512t) → Decode → Prefill chunk 2    │ │
│  └──────────────────────────────────────────────────────┘ │
│  Other requests: Get decode slots between chunks           │
│                                                             │
│  Result: First-token latency for long prompts goes from    │
│  10s+ to <1s. Other requests aren't blocked.              │
└─────────────────────────────────────────────────────────────┘
```

```python
# Chunked prefill configuration options
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    enable_chunked_prefill=True,
    max_num_batched_tokens=512,    # Max tokens per prefill chunk
    max_num_seqs=256,              # Max sequences in batch
    prefill_chunk_size=128,        # Even smaller chunks for fairness
)
```

---

## 4. Prefix Caching

When multiple requests share a common prefix (system prompt, system instructions), vLLM can cache the KV cache for that prefix and reuse it.

```
┌─────────────────────────────────────────────────────────────┐
│ PREFIX CACHING — THE INSIGHT                                │
│                                                             │
│  Request 1:                                                 │
│  [System Prompt: "You are a K8s expert..."][User: "what is  │
│  a PDB?"]                                                  │
│                                                             │
│  Request 2:                                                 │
│  [System Prompt: "You are a K8s expert..."][User: "explain  │
│  HPA"]                                                     │
│                                                             │
│  The system prompt is identical. Its KV cache can be       │
│  cached and reused!                                        │
│                                                             │
│  Without prefix caching: re-compute system prompt KV every  │
│  request = wasted GPU cycles                               │
│  With prefix caching: compute once, reuse for all similar   │
│  requests = ~30% throughput improvement for instruction-   │
│  tuned models                                               │
└─────────────────────────────────────────────────────────────┘
```

```bash
# vLLM prefix caching is automatic when prompt cache block size matches
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --enable-prefix-caching \
    --prompt-cache-block-size 16  # Match the KV cache block size
```

```python
# Manual prefix caching with vLLM
from vllm import LLM, SamplingParams

# First request — cache the system prompt
system_prompt = "You are a helpful Kubernetes assistant."
user_prompt_1 = "What is a PodDisruptionBudget?"

# Run with caching enabled
llm = LLM(model="meta-llama/Llama-2-7b-hf", enable_prefix_caching=True)

# The first request computes and caches the prefix
result1 = llm.generate([f"System: {system_prompt}\nUser: {user_prompt_1}"])

# Second request with same system prompt — KV cache reused
user_prompt_2 = "Explain HPA scaling behavior."
result2 = llm.generate([f"System: {system_prompt}\nUser: {user_prompt_2}"])

# Check cache hit (via profiling)
runner = llm.llm_engine.model_executor.driver_worker.model_runner
print(f"Prefix cache hits: {runner.block_manager.get_cache_hit_count()}")
```

---

## 5. The vLLM Scheduler Configuration

```python
# Key vLLM scheduling parameters
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",

    # Batching controls
    max_num_batched_tokens=8192,      # Max tokens processed in ONE forward pass
                                       # Higher = better throughput, worse latency for short reqs
    max_num_seqs=256,                 # Max sequences in batch
                                       # Higher = more concurrent, more memory

    # Memory controls
    gpu_memory_utilization=0.85,       # 85% GPU memory for KV cache
    max_model_len=8192,                # Max context length per sequence

    # Chunked prefill
    enable_chunked_prefill=True,       # Break prefill into chunks
    prefill_chunk_size=512,            # Size of each prefill chunk

    # Prefix caching
    enable_prefix_caching=True,        # Reuse KV for shared prefixes
)
```

```
┌─────────────────────────────────────────────────────────────┐
│ SCHEDULER CONFIGURATION GUIDE                               │
│                                                             │
│  max_num_batched_tokens:                                    │
│  → 512:   Low latency, lower throughput (good for chat)    │
│  → 8192:  Balanced (default)                               │
│  → 16384: High throughput, worse latency for short reqs    │
│                                                             │
│  max_num_seqs:                                              │
│  → 32:    Low concurrency, low memory                     │
│  → 256:   Default (good balance)                          │
│  → 1024:  High concurrency, high memory                   │
│                                                             │
│  gpu_memory_utilization:                                    │
│  → 0.80:  Conservative (more headroom)                     │
│  → 0.90:  Default (aggressive, maximize KV cache)         │
│  → 0.95:  Risky — may OOM under load                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Continuous vs Static Batching

Simulate both batching strategies and measure: (1) average time-to-first-token, (2) average completion time, (3) GPU utilization. Use varied request lengths.

### Exercise 2: Chunked Prefill Tuning

Benchmark vLLM with chunked prefill enabled vs disabled, measuring latency under mixed workload (short queries + long prompts).

### Exercise 3: Prefix Caching Impact

Measure the throughput improvement from prefix caching when 50% of requests share a common 500-token system prompt.

---

## Next Step

Continue to [vllm-speculative-decoding.md](./vllm-speculative-decoding.md) — speculative decoding, draft models, and latency optimization techniques.
