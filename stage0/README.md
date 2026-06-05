---
title: "Stage 0 — AI/ML Foundations Bridge"
description: Curriculum stage 0 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-0]
---

# Stage 0 — AI/ML Foundations Bridge

**Goal:** Build the mental models that connect your existing infrastructure knowledge to how ML systems actually work.

You're an engineer who understands trained systems — you know that Wazuh rules are hand-written signatures, that SIEM correlation engines run on threshold logic, that load balancers distribute based on measured capacity. ML models are the same concept, except the rules are learned from data instead of being written by hand. This stage names that connection and gives you the vocabulary to reason about ML systems.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **ML Foundations Bridge** | Supervised vs unsupervised vs RL, training vs inference — the vocabulary of ML | Can explain the difference between training and inference to a colleague |
| **Gradient Descent** | What "learning" actually means — not magic, just optimization | Can explain why more data + more training = better model (intuitively) |
| **Neural Networks** | Layers, weights, activations, loss functions — the anatomy of a neural net | Can trace a simple forward pass through a small network |
| **Tokenization** | How text gets broken into pieces, why token counts matter | Can estimate token count for a given text and know why it affects cost |
| **Embeddings** | Vectors representing meaning — the core data type of LLM applications | Can explain what an embedding vector represents, using cosine similarity |
| **API vs Open Source** | Provider landscape: OpenAI, Anthropic, Cohere, local models | Can choose the right model provider for a given use case |

---

## Why These Are Prerequisites

Every LLM application is ultimately an ML system. When you build a RAG pipeline, you're working with embedding models and vector stores. When you fine-tune, you're directly interacting with training concepts. When you debug a hallucination, you're dealing with the statistical nature of next-token prediction.

Without these foundations, you're memorising patterns. With them, you're reasoning from first principles.

---

## The Mental Shift: Infrastructure → ML

Before this stage, you probably think of "AI" as a black box that takes text and returns text.

After this stage, you also think of it as:

- A statistical system that learned patterns from data — not magic, not sentience
- A system with measurable failure modes (overfitting, hallucination, bias)
- An infrastructure component with cost models (token count, inference latency, GPU memory)
- A pipeline of transformations: text → tokens → embeddings → hidden states → output tokens

This is the same shift you made when you first learned that a database isn't magic — it's a B-tree with an ACID contract. LLMs have their own contracts, costs, and failure modes. Stage 0 gives you the vocabulary to reason about them.

---

## How Stage 0 Connects to Stage 1 (LLM Internals)

```
Stage 0: "How do ML systems learn? What is an embedding?"
Stage 1: "How does a transformer use embeddings to generate text?"

Tokenization (Stage 0) → Token IDs → Embedding lookup (Stage 1)
Gradient Descent (Stage 0) → How the transformer was trained (Stage 1)
Embeddings (Stage 0) → Attention mechanism uses embeddings (Stage 1)
```

Every concept in Stage 1 builds on Stage 0. If embeddings are fuzzy, attention will be fuzzy too.

---

## What Comes Next

After completing Stage 0, you will have the vocabulary and mental models to reason about LLM systems at the level of first principles — not just pattern-matching from blog posts. Stage 1 then shows you exactly how a transformer uses these concepts to generate text.

---

## Quick Reference

- **Training** — showing a model many examples so it learns patterns
- **Inference** — asking the trained model to make a prediction
- **Supervised learning** — learning from labeled data (input + correct output)
- **Unsupervised learning** — learning patterns from unlabeled data (e.g., word embeddings)
- **Reinforcement learning** — learning from rewards/punishments (RLHF)
- **Embedding** — a vector that represents meaning in N-dimensional space
- **Token** — a piece of text (word, subword, or character) that an LLM processes

---

## Status

- [ ] ML Foundations Bridge
- [ ] Gradient Descent
- [ ] Neural Networks
- [ ] Tokenization
- [ ] Embeddings
- [ ] API vs Open Source
