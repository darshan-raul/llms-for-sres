---
title: "2F — Token Budgeting"
description: Context length vs cost, truncation strategies, and maximizing the value of your context window
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, tokens, context-window, cost, truncation]
---

# 2F — Token Budgeting

**Module:** stage2/token-budgeting.md  
**Goal:** Master the management of token budgets — fitting maximum relevant content into limited context.  
**Prerequisites:** stage2/debugging-prompts.md, stage0/tokenization.md

---

## 1. The Token Budget Is Finite

Every LLM has a context window limit — the maximum tokens that fit in a single call. This is your **token budget**:

```
┌─────────────────────────────────────────────────────────────┐
│ Context Window (e.g., 128,000 tokens)                       │
│                                                              │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────┐ │
│ │ System Prompt│ │Conversation  │ │ Retrieval / Context   │ │
│ │  (fixed)     │ │  History     │ │  (variable)          │ │
│ │  2,000 tok   │ │  60,000 tok  │ │  66,000 tok max      │ │
│ └──────────────┘ └──────────────┘ └──────────────────────┘ │
│                                                              │
│ If system + history + context > window: TRUNCATE or FAIL    │
└─────────────────────────────────────────────────────────────┘
```

The budget is shared — you trade off between different components. More history = less room for retrieval. More system prompt = less room for everything.

---

## 2. The Token Budget Equation

For any LLM call:

```
tokens_available = context_window_size - output_buffer - system_prompt_tokens
tokens_for_history + tokens_for_retrieval <= tokens_available
```

```python
# Constants for this example
CONTEXT_WINDOW = 128_000   # GPT-4 Turbo
OUTPUT_BUFFER = 4_000      # Reserve for generated output
SYSTEM_PROMPT = 2_000       # System prompt tokens
HISTORY = 50_000            # Conversation history tokens

# What's left for retrieval?
available = CONTEXT_WINDOW - OUTPUT_BUFFER - SYSTEM_PROMPT - HISTORY
print(f"Available for retrieval: {available:,} tokens")  # → 72,000 tokens
```

**Key insight:** Most of your budget goes to history in long conversations. Retrieval competes with history.

---

## 3. Managing Conversation History

Long conversations eat your token budget. Strategies to manage:

### Strategy 1: Truncate (Simple, Loses Information)

```python
def truncate_history(messages, max_tokens=60_000):
    """Keep only the last N tokens of conversation history."""
    total_tokens = 0
    result = []

    for msg in reversed(messages):
        msg_tokens = estimate_tokens(msg["content"])
        if total_tokens + msg_tokens <= max_tokens:
            result.insert(0, msg)
            total_tokens += msg_tokens
        else:
            break  # oldest messages get dropped

    return result
```

### Strategy 2: Summarize (Smarter, Costs More Per Call)

```python
def summarize_old_messages(messages, max_tokens=60_000):
    """Summarize messages that exceed the budget."""
    total_tokens = 0
    preserved = []
    to_summarize = []

    for msg in messages:
        msg_tokens = estimate_tokens(msg["content"])
        if total_tokens + msg_tokens <= max_tokens:
            preserved.append(msg)
            total_tokens += msg_tokens
        else:
            to_summarize.append(msg)

    if to_summarize:
        summary = summarize_messages(to_summarize)  # LLM call
        preserved.insert(0, {"role": "system", "content": f"Prior conversation summary: {summary}"})

    return preserved
```

### Strategy 3: Semantic Pruning (Best, Most Complex)

Remove messages that are semantically irrelevant to the current query:

```python
def semantically_prune(messages, current_query, top_k=10):
    """Keep only messages most relevant to the current query."""
    # Embed all messages + current query
    query_emb = embed(current_query)
    msg_embs = [embed(msg["content"]) for msg in messages]

    # Keep top K by cosine similarity
    scores = [cosine_similarity(query_emb, m) for m in msg_embs]
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    return [messages[i] for i in sorted(top_indices)]
```

---

## 4. Retrieval Budget: Getting Maximum Value

When using RAG (Stage 3), your retrieval budget is what you have left after system prompt and history:

```python
def calculate_retrieval_budget(messages, system_prompt, context_window=128_000, output_buffer=4_000):
    """Calculate how many tokens available for retrieved context."""
    history_tokens = sum(estimate_tokens(m["content"]) for m in messages)
    system_tokens = estimate_tokens(system_prompt)

    retrieval_budget = context_window - output_buffer - system_tokens - history_tokens
    return max(0, retrieval_budget)

budget = calculate_retrieval_budget(
    messages=conversation_history,
    system_prompt="You are a Kubernetes SRE assistant. ..."
)
print(f"Retrieval budget: {budget:,} tokens = ~{budget // 4} words")
```

**The RAG implication (more in Stage 3):** Your retrieval chunks need to fit within this budget. Larger chunks = fewer chunks you can retrieve. Smaller chunks = more context but less depth per chunk.

---

## 5. Truncation Strategies

When content exceeds the budget, you must truncate. The strategy matters:

```python
# Strategy 1: Naive truncation (from the end — loses recent context)
# BAD — might cut off the most recent and relevant content
retrieved_chunks = retrieved_chunks[-max_chunks:]  # take from end

# Strategy 2: Naive truncation (from the beginning — loses early context)
# BAD for documents where structure matters (e.g., "the conclusion was...")
retrieved_chunks = retrieved_chunks[:max_chunks]  # take from start

# Strategy 3: Priority truncation
# BEST — keep highest-relevance chunks regardless of position
def priority_truncate(chunks, max_tokens):
    """Keep highest-relevance chunks, sorted by relevance."""
    result = []
    total = 0
    for chunk in sorted(chunks, key=lambda c: c["relevance"], reverse=True):
        chunk_tokens = estimate_tokens(chunk["text"])
        if total + chunk_tokens <= max_tokens:
            result.append(chunk)
            total += chunk_tokens
        else:
            break
    return result
```

**The golden rule:** Relevance ranking > position. Keep the most relevant content regardless of where it appears in the document.

---

## 6. Context Compression: summarizing Long Context

When you need to fit more than you can truncate, **summarize the context**:

```python
def compress_context(long_text, max_tokens=50_000):
    """Summarize long text to fit within token budget."""
    return client.chat.completions.create(
        messages=[
            {"role": "user", "content": f"""Compress this text into approximately {max_tokens} tokens.
Preserve:
- Key facts and figures
- Important names, dates, and identifiers
- Conclusions and recommendations
Discard:
- Redundant examples
- Elaborate explanations
- Tangential details

Text:
{long_text}

Compressed version:"""}],
        model="gpt-4o-mini"  # cheap model for compression
    ).choices[0].message.content
```

This is called **self-RAG** or **context compression** — using an LLM to summarize context before the main LLM call.

---

## 7. Token Counting in Practice

```python
# Using tiktoken for accurate counting
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # GPT-4's tokenizer

def count_tokens(text: str) -> int:
    return len(enc.encode(text))

def count_messages_tokens(messages: list) -> int:
    """Count tokens for a messages array (OpenAI format)."""
    num_tokens = 0
    for msg in messages:
        num_tokens += 4  # every message has overhead
        num_tokens += count_tokens(msg["content"])
        if msg.get("name"):
            num_tokens += count_tokens(msg["name"])
    num_tokens += 2  # assistant message overhead
    return num_tokens

# Estimate for a prompt
messages = [
    {"role": "system", "content": "You are a Kubernetes SRE assistant."},
    {"role": "user", "content": "Analyze pod status..."},
]
print(f"Total tokens: {count_messages_tokens(messages)}")
```

---

## 8. Cost Optimization

Token budgets directly translate to cost. Optimize:

```python
# Use cheaper models for summarization/compression
EXPENSIVE = "gpt-4o"      # $5/$15 per 1M tokens
CHEAP = "gpt-4o-mini"     # $0.15/$0.60 per 1M tokens (33x cheaper!)

def summarize_forRetrieval(text):
    """Use cheap model to compress context for expensive model."""
    compressed = client.chat.completions.create(
        model=CHEAP,
        messages=[{"role": "user", "content": f"Summarize: {text}"}]
    ).choices[0].message.content
    # Now use compressed text in your GPT-4o call
    return compressed
```

**Tiered prompting:** Use cheap models for filtering, summarization, and simple tasks. Reserve expensive models for complex reasoning.

---

## Exercises

### Exercise 1: Calculate Your Budget

Your context window is 128,000 tokens. System prompt is 2,000. You need a 4,000-token output buffer. Your conversation history so far is 45,000 tokens.

How many tokens do you have for retrieved context?

### Exercise 2: Truncation Strategy

You retrieve 8 chunks of 10,000 tokens each, but your budget only fits 50,000 tokens. Your chunks have relevance scores [0.95, 0.82, 0.71, 0.65, 0.58, 0.44, 0.31, 0.12].

Which chunks do you keep? What do you drop?

### Exercise 3: Cost Optimization

You have 1,000 API calls, each with 1,000 input tokens and 500 output tokens. Compare cost on:
1. GPT-4o at $5/$15 per 1M tokens
2. GPT-4o-mini at $0.15/$0.60 per 1M tokens

---

## Next Step

Stage 2 complete. Move to [stage3/README.md](../stage3/README.md) to start Stage 3 — RAG Pipelines.
