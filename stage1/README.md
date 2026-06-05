---
title: "Stage 1 — LLM Internals"
description: Curriculum stage 1 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-1]
---

# Stage 1 — LLM Internals

**Goal:** Understand what you're actually calling when you send a prompt. Not academic — operational.

When you call `chat.completions.create()` or send a prompt to an LLM API, something happens inside a neural network that produces text. Stage 1 opens that black box — just enough to reason about it when things go wrong in production.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **Transformer Architecture** | Attention mechanism, self-attention — the core of every modern LLM | Can explain why attention lets the model "see" all tokens simultaneously |
| **Next-Token Prediction** | How LLMs generate text — not magic, just probability | Can explain what temperature/top-p/top-k do to output diversity |
| **Context Window** | KV cache, positional encoding — why context has limits | Can debug a context overflow error and know how to truncate strategically |
| **Pre-training vs Fine-tuning vs RLHF** | What each training phase does to weights and behavior | Can explain why a fine-tuned model behaves differently from base |
| **Quantization** | INT8, INT4, GGUF, GPTQ — running large models on less GPU | Can decide whether to quantize and which method to use |
| **Inference Cost Models** | Tokens/second, memory bandwidth, throughput vs latency | Can estimate inference cost and latency for a given model |

---

## Why These Matter Operationally

You've debugged production incidents. You've tuned a database query, adjusted a thread pool, or watched a load balancer queue spike. LLM systems have the same operational concerns — plus a few new ones:

- **Context overflow** — like a buffer overflow, but for prompts
- **Token count** — like request size, directly affects cost and latency
- **Hallucination** — the model doesn't "know" things, it generates likely text
- **Quantization** — like compressing an image; quality vs size tradeoffs
- **Inference latency** — token generation is sequential, unlike most API calls

Understanding internals turns "the AI is giving wrong answers" into "the context window is too short and the prompt has a conflicting constraint."

---

## How Stage 1 Connects to Stage 2 (Prompt Engineering)

```
Stage 1: "What happens inside the transformer when a prompt is processed?"
Stage 2: "How do I write prompts that exploit how the transformer works?"

Attention (Stage 1) → System prompts work because attention distributes system instructions
Token limits (Stage 1) → Prompt truncation strategies (Stage 2)
Temperature (Stage 1) → When to use creative vs deterministic prompts (Stage 2)
```

Prompts aren't magic text — they're inputs to a specific computational process. Stage 1 shows you that process. Stage 2 shows you how to work with it.

---

## What Comes Next

After completing Stage 1, you will understand the transformer at a level that lets you debug prompt failures systematically — not by trial and error. Stage 2 then teaches you the craft of writing prompts that reliably produce the output you need.

---

## Quick Reference

- **Transformer** — neural network architecture using self-attention to process sequences
- **Attention** — mechanism that lets every token in a sequence "attend to" every other token
- **Next-token prediction** — the LLM generates one token at a time, each conditioned on all previous tokens
- **KV cache** — stores key/value projections to avoid recomputing attention for prior tokens
- **Positional encoding** — injects token position information since attention is order-agnostic
- **Quantization** — reducing weight precision (float32 → int8) to reduce memory/compute

---

## Status

- [ ] Transformer Architecture
- [ ] Next-Token Prediction
- [ ] Context Window
- [ ] Pre-training vs Fine-tuning vs RLHF
- [ ] Quantization
- [ ] Inference Cost Models
