---
title: "1C — Context Window"
description: KV cache, attention span, positional encoding — why context has limits and what happens when you overflow
author: darshan
created: 2026-06-05
tags: [stage-1, llm, context-window, kv-cache, positional-encoding, context-length]
---

# 1C — Context Window

**Module:** stage1/context-window.md  
**Goal:** Understand context window limits — why they exist, how KV cache works, and how to manage context overflow.  
**Prerequisites:** stage1/next-token-prediction.md

---

## 1. What Is the Context Window?

The **context window** is the maximum number of tokens the LLM can process in a single forward pass — input + conversation history + output. Everything you send to an LLM in one API call must fit within this window.

| Model | Context Window |
|-------|--------------|
| GPT-3.5 Turbo | 16,385 tokens |
| GPT-4 Turbo | 128,000 tokens |
| Claude 3.5 Sonnet | 200,000 tokens |
| Gemini 1.5 Flash | 1,000,000 tokens |
| Llama 3.1 | 128,000 tokens |
| GPT-4o | 128,000 tokens |

**Context window ≠ output limit.** You can generate far fewer tokens than the context window allows. The full window is for input + history.

```
Context window breakdown:
  ┌──────────────────────────────────────────────────────┐
  │ System prompt │ User message │ History  │ Output    │
  │ (2,000 tok)  │ (500 tok)    │ (80,000) │ (4,000)   │
  └──────────────────────────────────────────────────────┘
  Total: 86,500 tokens — must fit within 128K limit
```

---

## 2. Why Is There a Limit?

The context window limit is fundamentally a **memory and compute constraint**:

**Memory (KV Cache):** For every token in the context, the model must store Key and Value tensors for attention calculations. A larger context = larger KV cache = more GPU memory.

**Compute (Attention):** Self-attention is O(n²) in sequence length — doubling the context length quadruples the attention computation. This is why very long contexts are expensive.

```
Attention compute scales quadratically:
  1,000 tokens → 1,000,000 operations
  10,000 tokens → 100,000,000 operations
  100,000 tokens → 10,000,000,000 operations
```

**Physical limits baked into the architecture:**
- Positional encoding has a maximum position baked in (RoPE needs this)
- The model was trained with a specific context length — beyond that, it hasn't learned meaningful patterns
- Memory bandwidth becomes the bottleneck for very long contexts

---

## 3. The KV Cache: Avoiding Recomputation

Every time you generate a new token, the model would need to recompute attention over the entire context — including all tokens already processed. The **KV cache** solves this by caching the Key and Value tensors for all previous tokens.

```
Without KV cache (for each generated token):
  Forward pass through ALL layers over ALL tokens in context
  This would be O(n²) for EVERY generated token

With KV cache:
  First token: compute full forward pass, cache K and V for this token
  Second token: use cached K/V for previous tokens, only compute K/V for new token
  Result: O(n) per token instead of O(n²)
```

The KV cache lives in GPU memory. For a 70B parameter model:
- KV cache for 1,000 tokens: ~1-2 GB
- KV cache for 128,000 tokens: ~128-256 GB ← exceeds most GPUs

This is why long context windows require high GPU memory (H100s with 80-120 GB each), or why providers like vLLM use **PagedAttention** to manage KV cache like virtual memory.

---

## 4. Positional Encoding: The Limit Is Baked In

Recall from the architecture module: transformers use positional encoding to give tokens a sense of order. The original transformer used **absolute sinusoidal** positional encoding, which could theoretically handle any length.

Modern LLMs use **Rotary Positional Encoding (RoPE)** — and RoPE has an intrinsic length limit. The model is trained with a maximum position (e.g., 4096 for some models, 128K for Llama 3.1). Beyond this position, the positional information wraps around (degenerates) and the model loses track of token order.

```
RoPE rotation angle at position i:
  θ_i = base^(2i/d) where d = head dimension

After position > max_train_pos:
  θ values wrap → positions become indistinguishable
  Model degrades in ability to track order
```

This is why you can't just "extend" a model's context window by prompting — the positional encoding breaks down beyond its designed range. Techniques like **YaRN** or **ALiBi** can extend context, but require additional training.

---

## 5. Context Overflow: What Happens When You Exceed It

When your prompt + history exceeds the context window, you get an error:

```
OpenAI: "Maximum context length is 128000 tokens"
Anthropic: "context window size exceeded"
```

**What you can't do:** You can't just ignore the overflow — the API rejects it.

**What you must do:** Truncate or compress the context to fit. This is the core challenge of managing long conversations.

---

## 6. Strategies for Managing Context

### Strategy 1: Truncation
```python
# Simply cut off the oldest messages
MAX_TOKENS = 128000
SYSTEM_TOKENS = 2000
AVAILABLE = MAX_TOKENS - SYSTEM_TOKENS

# Truncate history from the oldest messages
while len(encoded_history) > AVAILABLE:
    removed = encoded_history.pop(0)  # remove oldest message
```

**Problem:** You lose early context entirely.

### Strategy 2: Summarization
```python
# Periodically summarize old messages
older_messages = conversation_history[:-10]  # keep last 10 messages
summary = llm.call(f"Summarize this conversation: {older_messages}")
conversation_history = summary + conversation_history[-10:]
```

**Problem:** Summaries can lose nuance. Adds tokens overhead.

### Strategy 3: Sliding Window (Hybrid)
```python
# Keep last N tokens + a summary of everything before
WINDOW_TOKENS = 80000
SUMMARY_TOKENS = 40000

window = conversation_history[-WINDOW_TOKENS:]
summary = cached_summary_of_older_history
context = summary + window
```

This is what many production systems use.

---

## 7. Context Management in RAG

RAG pipelines have the same problem — your retrieved context must fit in the context window alongside the prompt and history:

```
┌─────────────────────────────────────────────────────────────┐
│ Context Window: 128,000 tokens                              │
├──────────────┬──────────────────┬──────────────────────────┤
│ System (2K) │ History (50K)    │ Retrieval Budget (76K)   │
├──────────────┴──────────────────┴──────────────────────────┤
│                                                             │
│  Retrieval budget is what you can spend on retrieved chunks  │
│  If each chunk is ~500 tokens, you can fit ~150 chunks      │
│  But you want the BEST 10-20 chunks, not just any 150      │
└─────────────────────────────────────────────────────────────┘
```

**Stage 3 (chunking) and Stage 2 (token budgeting) cover this in depth.** The operational insight: context management is a first-class concern, not an afterthought.

---

## 8. The DevOps Mental Bridge

| Context Component | DevOps Equivalent |
|-----------------|------------------|
| Context window | Request buffer size / max payload |
| KV cache | Response caching (avoid recompute) |
| Attention O(n²) | Algorithmic complexity — quadratic = expensive |
| Positional encoding | Message sequence numbers in a queue |
| Truncation | Log rotation / tail trimming |
| Summarization | Log aggregation / rolling averages |
| Sliding window | Circular buffer / rolling window |
| Context overflow | 413 Request Entity Too Large |

---

## Exercises

### Exercise 1: Context Budget

Your app uses Claude 3.5 Sonnet (200K context). You need:
- System prompt: 3,000 tokens
- Output buffer: 5,000 tokens  
- Conversation history: 180,000 tokens

Do you fit? What are your options?

### Exercise 2: KV Cache

A colleague says: "Why can't we just cache the entire context for a conversation? That would make it faster."

What's the problem with this approach for very long conversations?

### Exercise 3: Why Quadratic?

Self-attention is O(n²). Using context window math, compute the relative compute cost of:
- 1,000 tokens vs 10,000 tokens
- 10,000 tokens vs 100,000 tokens

---

## Next Step

Continue to [pretraining-finetuning-rlhf.md](./pretraining-finetuning-rlhf.md) — what each training phase does to the model's behavior.
