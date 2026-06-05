---
title: "7A-1 — vLLM Architecture and PagedAttention"
description: Deep dive into vLLM's architecture — PagedAttention, KV cache management, and why vLLM is 10-24x faster than naive serving
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, pagedattention, kv-cache, inference, memory-management]
---

# 7A-1 — vLLM Architecture and PagedAttention

**Module:** stage7a/vllm-architecture-pagedattention.md  
**Goal:** Understand why vLLM dominates LLM serving — the PagedAttention algorithm, KV cache architecture, and memory management that enables 10-24x throughput improvement.  
**Prerequisites:** stage1/transformer-architecture.md, stage7/quantization-for-production.md

---

## 1. Why Naive LLM Serving is Slow

Traditional LLM serving: load model weights into GPU memory, process one request at a time.

```
┌─────────────────────────────────────────────────────────────┐
│ NAIVE SERVING — THE PROBLEM                                 │
│                                                             │
│  GPU Memory Layout (with naive KV cache):                   │
│                                                             │
│  ┌─────────────┬──────────────────────────┬──────────────┐ │
│  │ Model Weights│     Request 1 KV Cache  │  Fragmented  │ │
│  │   (~20GB)   │     (16K tokens)          │  Free Space  │ │
│  └─────────────┴──────────────────────────┴──────────────┘ │
│                                                             │
│  Problem: Request 1 uses 16K tokens. Request 2 comes in   │
│  but only 8K left. Must wait for Request 1 to finish.     │
│  GPU utilization: ~30%. Waste everywhere.                 │
│                                                             │
│  Another problem: KV cache grows unpredictably per request │
│  (variable length). Memory fragmentation. OOM kills.       │
└─────────────────────────────────────────────────────────────┘
```

The root cause: **KV cache is managed like pre-allocated static arrays**, but LLM requests have variable lengths.

---

## 2. PagedAttention — The Key Insight

PagedAttention (from the vLLM paper, 2023) borrows an idea from OS memory management: **paging**.

Instead of pre-allocating a contiguous block for each request's KV cache, divide memory into fixed-size **pages** (typically 16 tokens per page).

```
┌─────────────────────────────────────────────────────────────┐
│ PAGEDATTENTION — THE INSIGHT                                │
│                                                             │
│  OS virtual memory: "pages" of 4KB each                    │
│  PagedAttention: "pages" of 16 tokens each                │
│                                                             │
│  ┌────┬────┬────┬────┬────┬────┬────┬────┐               │
│  │ P1 │ P2 │ P3 │ P4 │ P5 │ P6 │ P7 │ P8 │  KV Cache     │
│  │16K │16K │16K │16K │16K │16K │16K │16K │  (256 tokens)│
│  └────┴────┴────┴────┴────┴────┴────┴────┘               │
│                                                             │
│  Request 1: uses P1, P2 (32 tokens)                       │
│  Request 2: uses P3, P4, P5 (48 tokens)                    │
│  Request 3: uses P6, P7 (32 tokens)                         │
│  All share the same memory pool. No fragmentation.          │
│  When P1 frees up → P8 can use it.                          │
└─────────────────────────────────────────────────────────────┘
```

**Result:** Memory utilization jumps from ~30% to ~90%. Throughput 10-24x higher.

---

## 3. vLLM Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ vLLM ARCHITECTURE                                            │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐ │
│  │                    Scheduler (Central)               │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐ │ │
│  │  │  Seq Group  │  │  Seq Group  │  │  Seq Group   │ │ │
│  │  │  Manager    │  │  Manager    │  │  Manager     │ │ │
│  │  └─────────────┘  └─────────────┘  └──────────────┘ │ │
│  └──────────────────────┬───────────────────────────────┘ │
│                          │                                  │
│  ┌──────────────────────▼───────────────────────────────┐ │
│  │              Block Manager                            │ │
│  │  Maps logical KV pages → physical GPU pages          │ │
│  └──────────────────────┬───────────────────────────────┘ │
│                          │                                  │
│  ┌──────────────────────▼───────────────────────────────┐ │
│  │           CUDA Kernels (PagedAttention)               │ │
│  │  Custom attention kernel with page-level memory access│ │
│  └──────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

Key components:

- **Scheduler**: Decides which sequences to run, when to pre-empt, when to batch
- **Block Manager**: Maps logical sequence positions to physical GPU memory pages
- **CUDA Kernels**: Custom attention implementation with page-level scatter/gather

---

## 4. The Block Manager Deep Dive

```python
class BlockManager:
    """
    Maps logical token positions to physical GPU memory pages.
    This is what enables PagedAttention.
    """
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size

        # Physical memory blocks (GPU side)
        self.physical_blocks = [None] * num_blocks

        # Reference counts — how many sequences share this block
        self.ref_count = [0] * num_blocks

        # Block table: maps sequence position → physical block
        # Example: {seq_id: [block_0, block_3, block_7, ...]}
        self.block_tables: dict[int, list[int]] = {}

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        """
        Allocate physical blocks for a new sequence.
        Returns list of physical block numbers.
        """
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        physical_blocks = []

        for _ in range(num_blocks_needed):
            block_id = self._find_free_block()
            self.physical_blocks[block_id] = seq_id
            self.ref_count[block_id] = 1
            physical_blocks.append(block_id)

        self.block_tables[seq_id] = physical_blocks
        return physical_blocks

    def append(self, seq_id: int, num_tokens: int) -> list[int]:
        """
        Allocate additional blocks for an existing sequence (token generation).
        """
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        physical_blocks = []

        for _ in range(num_blocks_needed):
            block_id = self._find_free_block()
            self.physical_blocks[block_id] = seq_id
            self.ref_count[block_id] = 1
            physical_blocks.append(block_id)

        self.block_tables[seq_id].extend(physical_blocks)
        return physical_blocks

    def fork(self, parent_seq_id: int, child_seq_id: int):
        """
        Fork a sequence (for beam search, speculative decoding).
        Shares physical blocks — copy-on-write.
        """
        parent_blocks = self.block_tables[parent_seq_id]
        child_blocks = []

        for block_id in parent_blocks:
            self.ref_count[block_id] += 1
            child_blocks.append(block_id)

        self.block_tables[child_seq_id] = child_blocks

    def free(self, seq_id: int):
        """
        Free all physical blocks for a sequence.
        Only actually frees when ref_count reaches 0.
        """
        for block_id in self.block_tables[seq_id]:
            self.ref_count[block_id] -= 1
            if self.ref_count[block_id] == 0:
                self.physical_blocks[block_id] = None  # Mark as free
```

---

## 5. Memory Calculation

```
┌─────────────────────────────────────────────────────────────┐
│ vLLM MEMORY BREAKDOWN                                       │
│                                                             │
│  For a 7B parameter model in FP16 (~14GB weights):         │
│                                                             │
│  ┌─────────────────────────────────────────┬──────────────┐ │
│  │ Component                              │ Memory       │ │
│  ├─────────────────────────────────────────┼──────────────┤ │
│  │ Model weights (FP16)                   │ ~14 GB       │ │
│  │ KV cache (per token, FP16)             │ 2 * 4096 *  │ │
│  │                                        │ 128 * seq_len│ │
│  │                                        │ = 1MB/token  │ │
│  │ Activations (per forward pass)         │ ~2-4 GB      │ │
│  ├─────────────────────────────────────────┼──────────────┤ │
│  │ Total for 2048-token context            │ ~14 + 2GB   │ │
│  └─────────────────────────────────────────┴──────────────┘ │
│                                                             │
│  With PagedAttention (90% memory utilization):              │
│  → KV cache capacity: 90% of ~32GB = ~28GB                 │
│  → Max concurrent tokens: 28GB / 1MB = ~28,000 tokens     │
│  → That's 14 concurrent 2048-token requests!               │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. Continuous Batching with PagedAttention

```python
class Scheduler:
    """
    vLLM's scheduler decides which sequences to run together.
    Continuous batching = add new sequences to running batch ASAP.
    """
    def __init__(self, max_tokens_per_batch: int):
        self.max_tokens = max_tokens_per_batch
        self.running_seqs: list[Sequence] = []
        self.waiting_seqs: list[Sequence] = []

    def schedule(self) -> Batch:
        """
        Returns a batch of sequences to run this iteration.
        """
        # 1. Preempt waiting sequences if we're at capacity
        total_tokens = sum(s.num_tokens for s in self.running_seqs)

        while total_tokens >= self.max_tokens and self.waiting_seqs:
            seq = self.waiting_seqs.pop(0)
            self._preempt(seq)  # Save state, free memory

        # 2. Add waiting sequences to running if there's room
        while self.waiting_seqs:
            seq = self.waiting_seqs[0]
            new_total = total_tokens + seq.num_tokens
            if new_total <= self.max_tokens:
                self.waiting_seqs.pop(0)
                self.running_seqs.append(seq)
                total_tokens = new_total
            else:
                break

        return Batch(sequences=self.running_seqs)
```

---

## 7. Comparison: vLLM vs Text Generation Inference (TGI)

```
┌─────────────────────────────────────────────────────────────┐
│ vLLM vs TGI — WHEN TO USE EACH                             │
│                                                             │
│  vLLM:                                                      │
│  → Best throughput (PagedAttention, continuous batching)   │
│  → Best for large batches, many concurrent requests        │
│  → Better memory utilization (2-10x more concurrent)      │
│  → Speculative decoding support                             │
│  → Best for: high-throughput production serving            │
│                                                             │
│  TGI (HuggingFace):                                        │
│  → Easier deployment (docker run single command)           │
│  → Better for rare/custom architectures                    │
│  → Better quantization support (bitsandbytes)              │
│  → Better for: development, experimentation                │
│                                                             │
│  Decision: vLLM for prod throughput. TGI for experimentation.│
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Calculate KV Cache Size

For a 70B parameter model (FP16), with 40GB GPU memory, and 2 bytes per token for KV cache, calculate: (1) max tokens in KV cache, (2) max concurrent 2048-token requests, (3) how PagedAttention's 90% utilization changes these numbers.

### Exercise 2: Block Manager Simulation

Implement a simplified block manager that allocates physical blocks for sequences and handles fork() with reference counting. Test with concurrent sequences of different lengths.

### Exercise 3: vLLM vs TGI Benchmark

Design an experiment to benchmark vLLM vs TGI with: (1) varying batch sizes, (2) varying context lengths, (3) measuring throughput (tokens/sec) and latency (time-to-first-token, end-to-end).

---

## Next Step

Continue to [vllm-memory-management.md](./vllm-memory-management.md) — detailed memory management, profiling, and OOM prevention strategies.
