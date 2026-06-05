---
title: "3A — Embedding Models"
description: How text gets converted to vectors — embedding models, dimensions, similarity search, and choosing the right one
author: darshan
created: 2026-06-05
tags: [stage-3, rag, embeddings, vector-search, text-embedding, cosine-similarity]
---

# 3A — Embedding Models

**Module:** stage3/embedding-models.md  
**Goal:** Understand how text becomes vectors — embedding models, dimension counts, similarity metrics, and which to use when.  
**Prerequisites:** stage0/embeddings.md, stage1/inference-cost-models.md

---

## 1. What Is an Embedding Model?

An embedding model converts text into a dense vector of numbers — an "embedding." Every piece of text (a sentence, paragraph, document) becomes a point in a high-dimensional space.

```
"Pod is running"     → [0.12, -0.34, 0.78, 0.02, ...]  (1536 dimensions)
"Container crashed"  → [0.09, -0.31, 0.82, 0.05, ...]
"The cat sat on mat" → [0.71,  0.22, -0.14, 0.88, ...]
```

The magic: **semantically similar text ends up close in vector space.** "Pod is running" and "Container crashed" are close because they're both Kubernetes status messages. "The cat sat on mat" is far away — it's about cats, not pods.

This is the foundation of RAG: you embed your documents, you embed the query, you find the closest document vectors to the query vector.

---

## 2. How Embedding Models Work

Embedding models are typically **contrastive learning** models trained to maximize similarity between semantically related text pairs and minimize similarity between unrelated text.

```
Training signal:
 "Kubernetes pod status"  vs  "Pod scheduling" → CLOSE (similar)
  "Kubernetes pod status"  vs  "Recipe for cake"    → FAR (dissimilar)
```

The model learns to push similar text together in vector space and unrelated text apart.

Modern embedding models are based on **BERT-style encoders** (not decoder-only LLMs) — bidirectional transformers that produce a single vector representation for the full input.

---

## 3. Key Embedding Model Providers

### OpenAI

```python
from openai import OpenAI
client = OpenAI()

# text-embedding-3-small:1536 dimensions, $0.02/1M tokens
# text-embedding-3-large: 3072 dimensions, $0.13/1M tokens
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Pod api-server-7f4b-x9pq2 is running"
)
vector = response.data[0].embedding # list of 1536 floats
```

| Model | Dimensions | Cost/1M tokens | MTEB Score |
|-------|-----------|----------------|-----------|
| text-embedding-3-small | 1536 | $0.02 | ~64% |
| text-embedding-3-large | 3072 | $0.13 | ~67% |
| ada v2 (older) | 1536 | $0.10 | ~60% |

### Voyage AI

```python
# voyage-3-lite: optimized for code and technical documents
# voyage-3: high quality,1024 dimensions
response = client.embeddings.create(
    model="voyage-3",
    input="kubectl get pods -n production"
)
```

### Cohere

```python
# embed-english-v3.0: 1024 dimensions, multilingual available
# Optimized for retrieval — good MTEB scores
response = client.embeddings.create(
    model="embed-english-v3.0",
    input="Kubernetes service mesh configuration"
)
```

### Local Models (Sentence Transformers)

```python
from sentence_transformers import SentenceTransformer

# All-MiniLM-L6-v2: 384 dimensions, fast, runs on CPU
# Good for local development and experimentation
model = SentenceTransformer('all-MiniLM-L6-v2')
vector = model.encode("Pod status check")
```

---

## 4. Dimension Count: Why It Matters

Higher dimensions = more nuanced representation, but:
- More memory to store
- Slower similarity search
- Higher API cost (sometimes)

```
Embedding dimension comparison:
  384 dims (MiniLM) → Fast, low memory, good quality
  1024 dims (Cohere)  → Balanced
  1536 dims (OpenAI)  → Standard for production
  3072 dims (OpenAI large) → More nuanced, higher cost
```

**The trade-off:** For most RAG applications, 1536 dimensions with OpenAI's embeddings is overkill in one direction and insufficient in another — it depends on your similarity threshold needs. For technical documentation, 1024-1536 is a good default.

---

## 5. Cosine Similarity: Measuring closeness

The standard similarity metric is **cosine similarity** — the cosine of the angle between two vectors:

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

- **1.0** = identical direction (perfect match)
- **0.0** = orthogonal (no relationship)
- **-1.0** = opposite direction (antirelated)

```python
import numpy as np

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Example
v1 = [0.1, 0.9, 0.2]
v2 = [0.15, 0.85, 0.18]
v3 = [0.9, 0.1, 0.3]

print(cosine_similarity(v1, v2))  # → ~0.98 (high similarity)
print(cosine_similarity(v1, v3))  # → ~0.22 (low similarity)
```

In practice, your vector database handles this — but understanding it helps you set appropriate similarity thresholds.

---

## 6. Choosing an Embedding Model

| Use Case | Recommended Model | Why |
|----------|-----------------|-----|
| General documents | text-embedding-3-small | Cheap, good quality |
| Code + technical | Voyage3 or Cohere | Optimized for code |
| Multi-lingual docs | Cohere embed-multilingual | 100+ languages |
| Local/dev experiments | all-MiniLM-L6-v2 | Free, CPU-friendly |
| High accuracy needs | text-embedding-3-large | Best quality, higher cost |
| Very long documents | jina-embeddings-v3 | 8192 token context |

**The practical default:** `text-embedding-3-small` for cost-sensitive production. `text-embedding-3-large` when retrieval quality is critical.

---

## 7. Embedding Cost vs Retrieval Quality

Embedding is a one-time cost (or periodic for changing documents). Retrieval quality affects every query.

```
Cost to embed 10,000 pages of Kubernetes docs:
 10,000 pages × ~500 tokens/page = 5M tokens
  text-embedding-3-small: 5M × $0.02/1M = $0.10

vs query cost (1M queries):
1M queries × 50 tokens/query = 50M tokens
  → Embedding cost is negligible compared to query LLM costs
```

**Insight:** Don't over-optimize embedding cost. It's almost always the smallest cost in a RAG pipeline.

---

## Exercises

### Exercise 1: Embedding Dimension Intuition

You switch from text-embedding-3-small (1536 dims) to text-embedding-3-large (3072 dims). What are the trade-offs?

### Exercise 2: Similarity Threshold

You compute cosine similarity between a query and 5 document chunks:
- Chunk A: 0.94
- Chunk B: 0.87
- Chunk C: 0.72
- Chunk D: 0.65
- Chunk E: 0.41

If you set a threshold of 0.75, which chunks do you retrieve? What might you miss?

### Exercise 3: API vs Local

When would you use a local embedding model (all-MiniLM) vs an API-based one (OpenAI)?

---

## Next Step

Continue to [vector-databases.md](./vector-databases.md) — storing and searching embeddings at scale.
