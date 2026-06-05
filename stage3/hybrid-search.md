---
title: "3F — Hybrid Search"
description: Combining dense vector search with sparse keyword search, reranking, and query expansion
author: darshan
created: 2026-06-05
tags: [stage-3, rag, hybrid-search, bm25, rrfranker, reciprocal-rank-fusion, query-expansion]
---

# 3F — Hybrid Search

**Module:** stage3/hybrid-search.md  
**Goal:** Combine multiple retrieval signals for better results than any single method alone.  
**Prerequisites:** stage3/rag-evaluation.md

---

## 1. The Limits of Pure Vector Search

Vector search finds *semantically similar* text. But it struggles with:

```
Query: "PodDisruptionBudget not working"
Documents: "PodDisruptionBudget (PDB) limits disruption"
```

The query and document use the same term — vector similarity should work. But what about:

```
Query: "OOMKilled exit code137"
Documents: "Exit code 137 indicates the container was killed by SIGKILL"
```

Here the document doesn't mention "OOMKilled" — the vector embedding must bridge the gap between "OOMKilled" and "SIGKILL" (which it can do partially). But keyword search would find it immediately.

**Hybrid search combines semantic (vector) + keyword (BM25) retrieval** to get both:

```
Vector search:  finds semantically related text (handles synonyms, paraphrases)
Keyword search: finds exact term matches (handles technical terms, acronyms, codes)
```

---

## 2. BM25: The Classic Keyword Search

BM25 (Best Matching25) is the probabilistic keyword search algorithm that powered search engines before transformers:

```python
# In Elasticsearch / OpenSearch, BM25 is the default
# In Weaviate, it's available as a module
# In Qdrant, sparse vectors can use BM25

results = client.search(
    collection_name="kubernetes-docs",
    query_text="OOMKilled exit code 137",  # Weaviate BM25
    search_type="bm25",
    limit=5
)
```

BM25 works by:
1. Tokenizing query and document
2. Computing term frequency (TF) — how often does the term appear?
3. Computing inverse document frequency (IDF) — how rare is the term across all documents?
4. Scoring based on TF × IDF, with length normalization

**BM25 strengths:**
- Exact term matching (acronyms, error codes, proper nouns)
- No embedding needed — interpretable
- Fast

**BM25 weaknesses:**
- Can't handle synonyms ("killed" vs "terminated")
- Can't handle misspellings
- Fails when query and document use different vocabulary

---

## 3. Reciprocal Rank Fusion (RRF)

When you have two retrieval methods returning different results, **RRF** combines them:

```python
def reciprocal_rank_fusion(results_a: list, results_b: list, k: int = 60) -> list:
    """
    Combine two ranked result lists using RRF.
    k is a constant that dampens the effect of lower-ranked results.
    """
    scores = {}

    # Score from list A
    for rank, item in enumerate(results_a):
        scores[item["id"]] = scores.get(item["id"], 0) + 1 / (k + rank + 1)

    # Score from list B
    for rank, item in enumerate(results_b):
        scores[item["id"]] = scores.get(item["id"], 0) + 1 / (k + rank + 1)

    # Sort by combined score
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused
```

**Why RRF works:** Items appearing in the top positions of either list get high scores. Items appearing in both lists get the sum of both. Items appearing only in lower positions of one list get a small boost.

---

## 4. Implementing Hybrid Search

### Weaviate (Native Hybrid)

```python
# Weaviate has hybrid search built-in
results = client.query.get("KubernetesDoc", ["text", "type"]).with_hybrid(
    query="PodDisruptionBudget configuration",  # queries both vector and BM25
    alpha=0.5  # 0.5 = equal weight vector and keyword
).with_limit(10).do()

# alpha controls the blend:
# alpha=0.0 → pure keyword (BM25 only)
# alpha=0.5 → equal weight
# alpha=1.0 → pure vector search
```

### Manual Hybrid with RRF

```python
def hybrid_search(query: str, vector_db, keyword_db, top_k: int = 10) -> list:
    # 1. Vector search
    query_emb = embed(query)
    vector_results = vector_db.query(query_emb, top_k=top_k * 2)

    # 2. Keyword search (BM25)
    keyword_results = keyword_db.search(query, top_k=top_k * 2)

    # 3. RRF fusion
    fused = reciprocal_rank_fusion(vector_results, keyword_results, k=60)

    return fused[:top_k]
```

### With Custom Weights

```python
def weighted_hybrid_search(query, vector_db, keyword_db, alpha=0.5, top_k=10):
    """
    alpha = weight for vector search (1-alpha for keyword)
    """
    vector_results = vector_db.query(embed(query), top_k=top_k * 2)
    keyword_results = keyword_db.search(query, top_k=top_k * 2)

    scores = {}
    for rank, item in enumerate(vector_results):
        scores[item["id"]] = scores.get(item["id"], 0) + alpha * (1 / (rank + 1))
    for rank, item in enumerate(keyword_results):
        scores[item["id"]] = scores.get(item["id"], 0) + (1 - alpha) * (1 / (rank + 1))

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
```

---

## 5. Query Expansion for Better Retrieval

Query expansion improves recall by adding related terms:

### Synonym Expansion

```python
def expand_with_synonyms(query: str) -> list[str]:
    synonyms = {
        "pod": ["container", "workload"],
        "OOMKilled": ["SIGKILL", "exit 137", "memory limit exceeded"],
        "PVC": ["PersistentVolumeClaim", "volume claim"],
        "HPA": ["HorizontalPodAutoscaler", "autoscaling"],
    }

    expanded = [query]
    for term, syns in synonyms.items():
        if term.lower() in query.lower():
            for syn in syns:
                expanded.append(query.replace(term, syn))

    return expanded
```

### HyDE for Expansion

As covered in module 3D — generate a hypothetical answer and use it as an additional query.

---

## 6. Re-ranking: The Final Step

After hybrid retrieval and fusion, **re-ranking** applies a more expensive relevance check:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ColBERT-style re-ranker: interaction-based similarity
tokenizer = AutoTokenizer.from_pretrained("colbert-ir/colbertv2.0")
model = AutoModelForSequenceClassification.from_pretrained("colbert-ir/colbertv2.0")

def rerank(query: str, chunks: list, top_k: int = 5) -> list:
    inputs = tokenizer(
        [query] * len(chunks),
        chunks,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    with torch.no_grad():
        scores = model(**inputs).logits.squeeze(-1)

    ranked_indices = torch.argsort(scores, descending=True)
    return [chunks[i] for i in ranked_indices[:top_k]]
```

**Re-ranking after hybrid fusion** ensures the final top-K is the most relevant, not just the most fusing-compatible.

---

## 7. Complete Hybrid Pipeline

```python
def production_hybrid_rag(query: str, vector_db, keyword_db, reranker, llm_client) -> str:
    # 1. Query expansion
    expanded_queries = expand_query(query)  # from module 3D

    # 2. Multi-query hybrid retrieval
    all_results = []
    for q in expanded_queries:
        vector_results = vector_db.query(embed(q), top_k=10)
        keyword_results = keyword_db.search(q, top_k=10)
        fused = reciprocal_rank_fusion(vector_results, keyword_results)
        all_results.extend(fused)

    # 3. Deduplicate
    unique = deduplicate_by_id(all_results)

    # 4. Re-rank
    top_chunks = [r["text"] for r in unique[:20]]  # get top 20 for reranker
    reranked = rerank(query, top_chunks, top_k=5)

    # 5. Context compression
    context = compress_context(query, reranked)

    # 6. Generate
    prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
    return llm_client.generate(prompt)
```

---

## Exercises

### Exercise 1: Alpha Tuning

You set alpha=0.0 for hybrid search. What happens? When might this be useful?

### Exercise 2: RRF k Parameter

The RRF formula uses k=60. What happens if you set k=1? What if you set k=1000?

### Exercise 3: Failure Mode

Vector search finds a semantically similar chunk. BM25 finds an exact term match. RRF combines them. When might this still fail?

---

## Next Step

Continue to [production-rag-patterns.md](./production-rag-patterns.md) — caching, guardrails, fallback strategies, and scaling.
