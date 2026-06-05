---
title: "0D — Tokenization"
description: How text gets broken into pieces for LLMs, token budgets, and why token count matters for cost and context
author: darshan
created: 2026-06-05
tags: [stage-0, llm, tokenization, tokens, cost, context-window]
---

# 0D — Tokenization

**Module:** stage0/tokenization.md  
**Goal:** Understand how LLMs process text — the token model, why token counts matter, and how to estimate them.  
**Prerequisites:** stage0/neural-networks.md

---

## 1. What Is a Token?

LLMs don't process text as characters or words. They process it as **tokens** — roughly word pieces.

A **token** is a chunk of text that the model sees as a single unit. It can be:
- A whole word ("kubernetes")
- A subword piece ("ition" as part of "ition")
- A single character ("x")
- A special token (padding, start-of-sequence, end-of-sequence)

The tokenization scheme (called a **tokenizer**) is trained on a large corpus. The most common scheme today is **Byte Pair Encoding (BPE)**, used by GPT-4, Claude, and most modern LLMs.

```
"kubernetes" → ["kuber", "netes"]    (2 tokens)
"kubernetes" → ["k", "ubernetes"]  (2 tokens, different tokenizer)
"K8s"        → ["K", "8", "s"] (3 tokens, special chars split)
```

---

## 2. Why Subwords? The Vocabulary Problem

If you tokenized by whole words, a language model would need a vocabulary of every word in every language it might encounter — plus every proper noun, every technical term, every neologism. Impossible.

BPE solves this by building a vocabulary of common character sequences. It starts with individual characters, then iteratively merges the most common adjacent pairs.

```
Start: ["a", "b", "c", ...] (single characters)
Step 1: merge "t" + "h" → "th" (very common in English)
Step 2: merge "th" + "e" → "the"
Step 3: merge "the" + "re" → "there"
...
Continue until vocabulary size = target (e.g., 50,000 tokens)
```

The result: common words become single tokens, rare words get split into subword pieces.

```
Common words:   "the", "is", "run" → 1 token each
Rare words:      "Llanfairpwll" → ["Llan", "fair", "pwll"] → 3 tokens
Technical terms: "kubernetes" → ["kuber", "netes"] → 2 tokens
```

---

## 3. Token Counts: Why They Matter

Token count is the primary unit of cost and context for LLMs:

### Cost
- OpenAI charges per token (input + output)
- Anthropic charges per token
- Most providers charge per token
- Fewer tokens = lower cost

### Context Window
- Every LLM has a maximum context window (e.g., 128K tokens for GPT-4 Turbo)
- Your prompt + retrieved context + conversation history + output must all fit in that window
- If you overflow, you must truncate — losing information

### Latency
- Token generation is sequential (next-token prediction)
- More tokens in = more tokens to process
- More tokens out = longer response time

---

## 4. How to Estimate Token Count

The rough rule of thumb: **1 token ≈ 4 characters ≈ 0.75 words** in English.

For a more accurate estimate, use a tokenizer library:

```python
# OpenAI's tiktoken
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # GPT-4's tokenizer
text = "Your Kubernetes cluster is running 47 pods across 3 nodes."
tokens = enc.encode(text)
print(f"Token count: {len(tokens)}")  # ~15 tokens

# Count bytes for rough estimate
byte_count = len(text.encode("utf-8"))
rough_tokens = byte_count // 4  # ~15 tokens
```

**For quick estimation:** `words × 1.3 = approximate tokens`. (Because average English word is ~4.5 characters, and 4.5/4 ≈ 1.1, with overhead for tokenization edge cases.)

---

## 5. Token Budgets: Context Management

Every LLM call has a token budget — the maximum that fits in the context window:

```
┌─────────────────────────────────────────────────────────────┐
│  Context Window (e.g., 128,000 tokens)                      │
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │ System Prompt │  │ History │  │ Output Buffer    │ │
│  │ (2,000 tok)   │  │ (80,000 tok)  │  │ (4,000 tok max)  │ │
│  └──────────────┘  └──────────────┘  └──────────────────┘ │
│ ↑                                     │
│                   This is your retrieval budget            │
│                   (what you can fit from your documents)    │
└─────────────────────────────────────────────────────────────┘
```

**The retrieval budget problem:** If your system prompt is 2,000 tokens and you need4,000 tokens for output, you have 122,000 tokens for everything else. But you also need to fit conversation history. That leaves, say, 100,000 tokens for retrieved context. Your RAG pipeline needs to make that 100,000 tokens count.

**Stage 2 (token budgeting) covers this in depth.** Stage 3 (chunking) covers how to split documents to fit the most relevant content in this budget.

---

## 6. Tokenization Quirks

### Spaces and Punctuation
```python
# Spaces are separate tokens
"a b c"  → ["a", " b", " c"]  → 3 tokens
"abc"    → ["abc"]             → 1 token  (faster, cheaper)
```

### Numbers
```python
# Numbers are often split character-by-character
"1234" → ["123", "4"]  # varies by tokenizer
"2024" → ["20", "24"]  # or this way
```
This is why numbers often cost more than you'd expect.

### Case
```python
# Case differences matter
"Hello" vs "hello" → different tokens
```
Case normalization before tokenization can save tokens.

### Special Characters
```python
# URLs get fragmented
"https://kubernetes.io/docs" → ["https", "://", "kubernetes", ".io", "/", "docs"]
# That's 6 tokens for a URL that a human reads as 1
```

---

## 7. The DevOps Angle

| Tokenization | DevOps Equivalent |
|-------------|------------------|
| Token count = cost | Request size = egress cost |
| Context window = max request size | Buffer size = max request size |
| Truncation = dropped log lines | Log sampling = dropped events |
| Token budget management | Request coalescing / batching |
| URL tokenization overhead | Serialization bloat |

---

## Exercises

### Exercise 1: Estimate Token Count

Roughly how many tokens is this prompt?

```
"Debug the following: our Kubernetes pods in the production cluster are experiencing elevated latency on the /api/v2/users endpoint. Memory usage looks normal. CPU is elevated on the nodes running the API pods. The database is on a separate node group."
```

Use: words × 1.3 ≈ tokens.

### Exercise 2: Context Budget

Your context window is 128,000 tokens. You need:
- System prompt: 2,000 tokens
- Output buffer: 4,000 tokens
- Conversation history:30,000 tokens

How many tokens do you have for retrieved context?

### Exercise 3: Tokenization Inefficiency

Which of these is likely to use more tokens?
1. A URL like `https://mykubernetescluster-prod.example.com/api/v2/deployments/status`
2. The same URL written as "the cluster deployment status endpoint"

Why?

---

## Next Step

Continue to [embeddings.md](./embeddings.md) — vectors representing meaning, the core data type of RAG.
