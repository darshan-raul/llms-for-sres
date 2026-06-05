---
title: "0E — Embeddings"
description: Vectors representing meaning, cosine similarity, vector math — the core data type of RAG pipelines
author: darshan
created: 2026-06-05
tags: [stage-0, llm, embeddings, vector, cosine-similarity, rag]
---

# 0E — Embeddings

**Module:** stage0/embeddings.md  
**Goal:** Understand what embeddings are, why they matter, and how they enable semantic search.  
**Prerequisites:** stage0/tokenization.md

---

## 1. What Is an Embedding?

An **embedding** is a list of numbers (a vector) that represents the meaning of text. The magic is that **texts with similar meanings have similar vectors**.

You can embed:
- A word ("kubernetes" → [0.23, -0.41, 0.87, ...])
- A sentence ("deploy a pod" → [0.45, -0.12, 0.67, ...])
- A document (an entire runbook → [0.33, -0.28, 0.91, ...])

The same model that produces the embedding can embed any of these — the dimensionality stays the same (typically 256 to 3072 dimensions).

```
"kubernetes" → [0.23, -0.41, 0.87, 0.12, -0.55, ...]  (1536 dims for OpenAI ada-002)
"docker"    → [0.25, -0.39, 0.85, 0.14, -0.53, ...]  (similar vector)
"car"       → [-0.44, 0.21, -0.18, 0.67, 0.33, ...]  (very different vector)
```

The key insight: **similar meanings → similar vectors → small distance between vectors**.

---

## 2. Why Embeddings Exist

LLMs process text as numbers. The embedding layer converts token IDs (from tokenization) into dense vectors that capture semantic meaning.

This is learned: during pre-training, the model learns which words appear in similar contexts and adjusts embeddings so that words used similarly have similar vectors. "Kubernetes" and "Docker" appear in similar contexts (containerization, orchestration, pods), so they end up with similar embeddings.

**The problem embeddings solve:** Computers can't compare meanings directly. "run a pod" and "execute a container" mean the same thing but look completely different as strings. Embeddings convert meaning to numbers so we can compare them.

---

## 3. Cosine Similarity: Measuring Meaning

The most common way to compare embeddings is **cosine similarity** — the cosine of the angle between two vectors.

```
Cosine similarity = 1.0  → vectors point in exactly the same direction (identical meaning)
Cosine similarity = 0.0  → vectors are orthogonal (unrelated)
Cosine similarity = -1.0 → vectors point in opposite directions (opposite meaning)
```

For most semantic search, you want cosine similarity close to 1.0:

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Two sentences about containers
a = np.array([[0.23, -0.41, 0.87, 0.12]])  # "kubernetes orchestrations"
b = np.array([[0.25, -0.39, 0.85, 0.14]])  # "docker containers"

cosine_similarity(a, b)  # → 0.9997  (very similar!)

# One about cars
c = np.array([[-0.44, 0.21, -0.18, 0.67]])  # "cars are vehicles"

cosine_similarity(a, c)  # → 0.04  (basically unrelated)
```

This is how RAG pipelines find semantically relevant documents: embed the query, compare to all document embeddings, return the closest matches.

---

## 4. Embedding Models: Who Provides Them

Embedding models are specialized models optimized for producing high-quality embeddings. The most common:

| Model | Dimensions | Provider | Notes |
|-------|-----------|----------|-------|
| **ada-002** | 1536 | OpenAI | Most used, good quality, paid per token |
| **embed-v3** | 3072 | Google | Used with Gemini, higher dims |
| **Cohere-embed-v3** | 1024 | Cohere | Good quality, has multilingual support |
| **sentence-transformers** |384-1024 | Open source | Local, free, many variants |
| **bge-large** | 1024 | Open source | High quality, local, Chinese origin |

For most production RAG pipelines, **ada-002** is the default choice — good quality, easy API, widely supported. Local models (sentence-transformers, bge) are popular when you need data privacy or cost savings.

---

## 5. Embedding in a RAG Pipeline

Embeddings are the bridge between your documents and the LLM's understanding:

```
Document: "To restart a stuck pod, use kubectl delete pod<name> -n <namespace>"
         ↓ (embedding model)
Vector:  [0.23, -0.41, 0.87, ...]  (1536 dimensions)
         ↓ (store in vector DB)
Query:   "how do I fix a crashed container?"
         ↓ (same embedding model)
Vector:  [0.22, -0.40, 0.86, ...]
         ↓ (cosine similarity search)
Top match: "To restart a stuck pod..." (similar vector!)
         ↓ (inject into LLM prompt)
LLM generates answer using the retrieved context
```

This is the core of RAG: embed everything, store it, embed the query, find the closest matches, feed them to the LLM.

---

## 6. The Dimensionality Tradeoff

Higher dimensionality embeddings capture more nuanced relationships — but they're slower to compute, use more memory, and require more storage.

| Dimensionality | Use Case |
|---------------|----------|
| 256-384 | Fast, low memory, good for simple semantic search |
| 768-1024 | Balanced — most open-source models use this range |
| 1536-3072 | High quality, semantic nuance, OpenAI/Cohere defaults |

The quality of the embedding model matters more than the dimensionality. ada-002 at 1536 dims beats most open-source models at 1024 dims.

---

## 7. The DevOps Mental Bridge

| Embeddings | DevOps Equivalent |
|------------|------------------|
| Embedding model | Indexing service (Elasticsearch, etc.) |
| Vector storage | Search index |
| Cosine similarity | Relevance scoring |
| Semantic search | Full-text search (but meaning-based, not keyword-based) |
| Dimension count | Index field count |
| Embedding update | Index refresh / re-index |

The key difference from traditional search: semantic search finds meaning even when the exact words don't match. "How do I restart a service?" finds "To restart a stuck pod..." without the word "restart" being in the document.

---

## Exercises

### Exercise 1: Cosine Similarity Intuition

Given these cosine similarities, which document is the best match for the query?

```
Query: "pod is out of memory"
Doc A similarity: 0.95
Doc B similarity: 0.12
Doc C similarity: 0.03
```

### Exercise 2: Embedding vs Keyword Search

A colleague says: "We already have Elasticsearch, why do we need embeddings?"

How would you explain the difference?

### Exercise 3: Embedding Cost

OpenAI ada-002 costs $0.0001 per 1,000 tokens. You have 10,000 documents averaging 500 tokens each.

What does it cost to embed your entire corpus?

Hint: 10,000 × 500 = 5,000,000 tokens.

---

## Next Step

Continue to [api-vs-open-source.md](./api-vs-open-source.md) — the provider landscape for LLMs.
