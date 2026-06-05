---
title: "3B — Vector Databases"
description: Pinecone, Weaviate, Chroma, pgvector, Qdrant — storing and searching embeddings at scale
author: darshan
created: 2026-06-05
tags: [stage-3, rag, vector-database, pinecone, weaviate, chroma, pgvector, qdrant, ann-search]
---

# 3B — Vector Databases

**Module:** stage3/vector-databases.md  
**Goal:** Understand how vector databases store embeddings and find nearest neighbors — and choose the right one for your use case.  
**Prerequisites:** stage3/embedding-models.md

---

## 1. Why You Need a Vector Database

Storing embeddings in a regular database works until you need to search them:

```python
# Naive approach: store vectors in PostgreSQL
SELECT * FROM documents
WHERE embedding<-> '[0.12, -0.34, ...]'  -- this does NOT work efficiently
LIMIT 5
```

This would require computing cosine similarity against every row — O(n) with n = your document count. For 10 million chunks, that's prohibitively slow.

A vector database uses **Approximate Nearest Neighbor (ANN)** algorithms to find close vectors without scanning everything — typically O(log n) to O(1) depending on accuracy settings.

---

## 2. How ANN Search Works

ANN (Approximate Nearest Neighbor) search trades a small amount of accuracy for massive speed:

```
Exact search (brute force):
 Query all10M vectors → find top 5 →100% accurate but slow
  Time: O(n × d) where n=documents, d=dimensions

ANN search (approximate):
  Index the vectors into a graph/hyperplane structure
  Query the index → find top 5 approximately → 95-99% accurate, fast
  Time: O(log n × d)
```

The key ANN algorithms:

| Algorithm | Used By | Strengths | Tradeoffs |
|-----------|---------|-----------|-----------|
| **HNSW** | Qdrant, Weaviate, Milvus | Excellent recall, fast | High memory during indexing |
| **IVF (Inverted File)** | pgvector, Pinecone | Good recall, memory efficient | Requires training data |
| **PQ (Product Quantization)** | Many | Very memory efficient | Lower recall for high dims |
| **LSH (Locality Sensitive Hashing)** | Simple use cases | Fast, interpretable | Lower accuracy |

**HNSW (Hierarchical Navigable Small World)** is the most commonly used algorithm in modern vector databases — it's a multi-layer graph where search starts at the top (sparse) and narrows down (dense).

---

## 3. The Major Vector Databases

### Pinecone (Managed Cloud)

```python
import pinecone

# Initialize
pinecone.init(api_key="[REDACTED]", environment="us-east-1")
index = pinecone.Index("kubernetes-docs")

# Upsert vectors
index.upsert([
    ("doc1", [0.12, -0.34, ...], {"text": "PodDisruptionBudget...", "namespace": "production"}),
    ("doc2", [0.09, -0.31, ...], {"text": "HorizontalPodAutoscaler...", "namespace": "default"}),
])

# Query
query_embedding = embed("How do I configure pod disruption budgets?")
results = index.query(vector=query_embedding, top_k=5, include_metadata=True)
```

**Pinecone pros:** Zero-ops managed service, serverless option, scales automatically.  
**Pinecone cons:** Cost, vendor lock-in, no local development option.

### Weaviate (Open Source / Managed)

```python
import weaviate

client = weaviate.Client("http://localhost:8080")

# Add vectors with full object storage
client.data_object.create(
    class_name="KubernetesDoc",
    data_object={"text": "PodDisruptionBudget limits how many pods...", "type": "concept"},
    vector=embedding
)

# Query with hybrid search (vector + keyword)
results = client.query.get("KubernetesDoc", ["text", "type"]).with_hybrid(
    query="pod disruption budget",
    alpha=0.5  # 0.5 = equal weight vector and keyword search
).do()
```

**Weaviate pros:** Open source, hybrid search built-in, good for multi-modal.  
**Weaviate cons:** Operational overhead if self-hosted.

### Chroma (Local / Python-first)

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("kubernetes-docs")

# Add documents (Chroma handles embedding if you want)
collection.add(
    documents=["PodDisruptionBudget limits disruption...",
               "HorizontalPodAutoscaler scales pods..."],
    ids=["doc1", "doc2"],
    metadatas=[{"type": "concept"}, {"type": "resource"}]
)

# Query
results = collection.query(
    query_texts=["How to configure pod disruption?"],
    n_results=5
)
```

**Chroma pros:** Simplest to get started, great for local dev and experimentation.  
**Chroma cons:** Not designed for production scale, limited query types.

### pgvector (PostgreSQL Extension)

```python
# Enable extension
# CREATE EXTENSION IF NOT EXISTS vector;

# Add vector column
# CREATE TABLE documents (
#     id SERIAL PRIMARY KEY,
#     content TEXT,
#     embedding vector(1536)
# );

# Query with pgvector
result = db.execute("""
    SELECT content, 1 - (embedding <=> %s) AS similarity
    FROM documents
    ORDER BY embedding <=> %s
    LIMIT 5
""", (query_embedding, query_embedding))
```

**pgvector pros:** If you already use Postgres, zero new infrastructure. ACID transactions.  
**pgvector cons:** Not as optimized as dedicated vector DBs for very large datasets (>1M vectors starts to show).

### Qdrant (Open Source / Rust)

```python
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
client.upsert(
    collection_name="kubernetes-docs",
    points=[
        {"id": 1, "vector": embedding, "payload": {"text": "PodDisruptionBudget..."}},
        {"id": 2, "vector": embedding2, "payload": {"text": "HPA configuration..."}},
    ]
)

# Filtered query
results = client.search(
    collection_name="kubernetes-docs",
    query_vector=query_embedding,
    query_filter={"must": [{"key": "namespace", "match": {"value": "production"}}]},
    limit=5
)
```

**Qdrant pros:** Written in Rust (fast, memory-safe), excellent filtering, good performance.  
**Qdrant cons:** Newer, smaller community than some alternatives.

---

## 4. Filtered Search: The Key Feature

The most important feature beyond vector search is **filtered search** — combining vector similarity with metadata filters.

```python
# Find chunks about production pods, NOT staging
results = index.query(
    vector=query_embedding,
    top_k=10,
    filter={
        "namespace": {"$eq": "production"},
        "type": {"$in": ["concept", "resource"]}
    }
)
```

This is critical for RAG: you want to retrieve relevant content, but **filtered to the right scope** (e.g., the namespace the user is asking about).

---

## 5. Choosing a Vector Database

```
┌─────────────────────────────────────────────────────────────┐
│ Local development / prototyping? │
│ Yes → Chroma (simplest, Python-native)                       │
│ No ↓                                                        │
│ Already using PostgreSQL, < 1M vectors?                     │
│ Yes → pgvector (no new infrastructure)                      │
│ No ↓                                                        │
│ Need managed service, production scale?                     │
│ Yes → Pinecone (zero-ops) or Qdrant Cloud (good support)    │
│ No ↓                                                        │
│ Want open source + hybrid search? │
│ Yes → Weaviate                                              │
│ No → Qdrant (Rust-based, fast, good filtering)              │
└─────────────────────────────────────────────────────────────┘
```

| DB | Best For | Scale | Cost |
|----|---------|-------|------|
| Chroma | Local dev, experiments | <100K vectors | Free |
| pgvector | Postgres shops, small-medium | <1M vectors | Free (ext) |
| Qdrant | Production, good filtering | 100M+ vectors | Free/$ managed |
| Weaviate | Multi-modal, hybrid search | 10M+ vectors | Free/$ managed |
| Pinecone | Zero-ops, serverless | Unlimited | $$$

---

## 6. Indexing Time vs Query Speed

When you bulk-load vectors, the database builds an index. This takes time:

```
10,000 vectors: seconds to index
1,000,000 vectors: minutes to index
10,000,000 vectors: hours to index (HNSW builds a graph)
```

For production, plan for index build time. Some databases support **incremental indexing** (add vectors without rebuilding the full index).

---

## Exercises

### Exercise 1: Architecture Choice

For each scenario, which vector DB would you choose?

1. You're building a RAG prototype on your laptop,5,000 Kubernetes documents.
2. You're building production RAG for 50,000 support tickets, already using Postgres.
3. You're building a multi-tenant SaaS product where each tenant has their own namespace.

### Exercise 2: ANN vs Exact

A colleague says: "ANN search is always worse than exact search." What's the counter-argument?

### Exercise 3: Filtering

You have Kubernetes documentation indexed with metadata: `{namespace, type, version}`. A user asks: "How do I configure HPA in production?"

What metadata filter would you apply? Why might filtering hurt in some cases?

---

## Next Step

Continue to [chunking-strategies.md](./chunking-strategies.md) — how to split documents for optimal retrieval.
