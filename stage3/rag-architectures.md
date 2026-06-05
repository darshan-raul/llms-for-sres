---
title: "3D — RAG Architectures"
description: Naive RAG, Advanced RAG, Modular RAG — the three paradigms of retrieval-augmented generation
author: darshan
created: 2026-06-05
tags: [stage-3, rag, naive-rag, advanced-rag, modular-rag, rag-architecture, retrieval]
---

# 3D — RAG Architectures

**Module:** stage3/rag-architectures.md  
**Goal:** Understand the three RAG architecture paradigms — from simple to production-grade.  
**Prerequisites:** stage3/chunking-strategies.md

---

## 1. The Three Paradigms

RAG architectures have evolved through three stages:

```
Naive RAG (2022-2023):
  Query → Embed → Retrieve → Generate
  Simple, but lots of quality problems

Advanced RAG (2023):
  Query → Pre-query optimization → Embed → Retrieve → Post-retrieval refinement → Generate
  Addresses retrieval quality issues

Modular RAG (2023+):
  Flexible pipeline of specialized components
  Mix and match: routing, caching, multiple retrievers, tools
```

---

## 2. Naive RAG: The Simple Pipeline

The original RAG pattern — retrieve and generate, no frills:

```python
def naive_rag(query: str, vector_db, llm_client) -> str:
    # Step 1: Embed the query
    query_embedding = embed(query)

    # Step 2: Retrieve top-K chunks
    results = vector_db.query(query_embedding, top_k=5)
    context_chunks = [r["text"] for r in results]

    # Step 3: Build prompt with retrieved context
    prompt = f"""Answer the question using only this context.

Context:
{chr(10).join(context_chunks)}

Question: {query}
Answer:"""

    # Step 4: Generate
    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
```

**The pipeline:**
```
User Query → Embed → Vector DB (top-5) → LLM → Answer
```

**Problems with Naive RAG:**
1. **Retrieval quality:** Top-5 might include irrelevant chunks
2. **Context dilution:** Irrelevant context mixes with relevant
3. **No query expansion:** Original query might not match document language
4. **No ranking refinement:** Raw similarity scores, not optimized for answer quality
5. **No fallback:** If retrieval misses, generation suffers

---

## 3. Advanced RAG: Retrieval Quality at Every Stage

Advanced RAG adds optimization before and after retrieval:

```python
def advanced_rag(query: str, vector_db, llm_client) -> str:
    # === PRE-QUERY OPTIMIZATION ===

    # Step 1: Query expansion — reformulate the query to match document language
    expanded_queries = expand_query(query)  # e.g., HyDE or multi-query expansion

    # === RETRIEVAL ===

    # Step 2: Retrieve from multiple rewritten queries
    all_results = []
    for q in expanded_queries:
        q_emb = embed(q)
        results = vector_db.query(q_emb, top_k=5)
        all_results.extend(results)

    # Step 3: Deduplicate
    unique_results = deduplicate_by_id(all_results)

    # === POST-RETRIEVAL REFINEMENT ===

    # Step 4: Re-rank — prioritize chunks most relevant to answering
    reranked = rerank(query, unique_results, top_k=5)

    # Step 5: Context compression — extract only relevant sentences from chunks
    compressed = compress_context(query, reranked)

    # === GENERATION ===

    prompt = f"""Answer the question using only this context.

Context:
{compressed}

Question: {query}
Answer:"""

    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
```

**The Advanced RAG pipeline:**
```
Query → Query Expansion (multi-query/HyDE)
 → Embed (multiple queries)
     → Retrieve → Deduplicate
     → Re-rank (Cross-encoder or ColBERT)
     → Context Compression
     → Generate
```

---

## 4. Query Expansion Techniques

### Multi-Query Expansion

Generate multiple versions of the query from different angles:

```python
def expand_query(query: str) -> list[str]:
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Generate 3 different versions of this query that might
appear in technical documentation. Return as a JSON array.

Query: {query}

Versions:"""
        }]
    )
    return json.loads(response.choices[0].message.content)
```

```
Original: "How do I configure pod disruption?"
Expanded: [
 "PodDisruptionBudget configuration example",
  "Kubernetes PDB setup and YAML",
  "voluntary disruption budget resource"
]
```

### HyDE (Hypothetical Document Embeddings)

Generate a hypothetical "ideal" answer, then embed that alongside the query:

```python
def hyde_expand(query: str) -> list[str]:
    # Generate a hypothetical answer
    hypothetical = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Write a brief hypothetical answer to this query
as if it were in a Kubernetes documentation page:

Query: {query}

Answer:"""
        }]
    ).choices[0].message.content

    return [query, hypothetical]  # embed both
```

The idea: the hypothetical answer uses documentation-style language, which may match the actual documents better than the user's query.

---

## 5. Re-ranking: The Quality Multiplier

After initial retrieval, re-ranking applies a more expensive (but more accurate) relevance check:

```python
from sentence_transformers import CrossEncoder

# Cross-encoder: runs both query and document through a BERT-style model
# Much more accurate than embedding similarity, but too slow for initial search
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank(query: str, results: list, top_k: int = 5) -> list:
    pairs = [(query, r["text"]) for r in results]
    scores = reranker.predict(pairs)

    # Sort by cross-encoder score, not embedding similarity
    ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
    return [r for r, _ in ranked[:top_k]]
```

**Why this works:** Embedding similarity is good at finding *related* text, but cross-encoder relevance is better at finding text that *answers the question*.

---

## 6. Context Compression: Remove the Noise

After re-ranking, compress each chunk to only the relevant parts:

```python
def compress_context(query: str, chunks: list) -> str:
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Extract only the sentences from each chunk that are
relevant to answering this query. Discard everything else.
Return the extracted sentences joined by newlines.

Query: {query}

Chunks:
{chr(10).join(f'---CHUNK {i}---\n{c}' for i, c in enumerate(chunks))}

Extracted:"""
        }]
    )
    return response.choices[0].message.content
```

This removes the 70% of each chunk that doesn't help answer the specific question.

---

## 7. Modular RAG: Composable Components

Modular RAG treats each step as a replaceable module:

```
┌─────────────────────────────────────────────────────────────┐
│ MODULAR RAG COMPONENTS                                      │
│                                                             │
│   Query Module:     Rewrite, Expand, Decompose (multi-hop) │
│   Retrieval Module: Vector, BM25, Knowledge Graph, SQL │
│   Post-processing:  Re-rank, Compress, Filter │
│   Generation Module: Standard, Chain-of-Thought, Tool-use  │
│   Feedback Module:  Retrieval grading, Hallucination guard │
│ Routing Module:   Route to specialized retrievers        │
└─────────────────────────────────────────────────────────────┘
```

You can swap components based on query type:

```python
def modular_rag(query: str, vector_db, kg_db, llm_client) -> str:
    # Route: what type of query is this?
    query_type = classify_query(query)  # "factual", "procedural", "multi-hop"

    if query_type == "factual":
        # Simple factual query → vector retrieval is enough
        chunks = vector_db.query(embed(query), top_k=3)

    elif query_type == "procedural":
        # Procedural → prioritize step-by-step documents
        chunks = vector_db.query(
            embed(query),
            top_k=5,
            filter={"type": "runbook", "has_steps": True}
        )

    elif query_type == "multi-hop":
        # Multi-hop → use knowledge graph to decompose
        sub_queries = kg_decompose(query)
        results = [vector_db.query(embed(q), top_k=3) for q in sub_queries]
        chunks = merge_and_rerank(results)

    # Generate with type-specific prompt
    prompt = build_prompt(query, chunks, query_type)
    return llm_client.generate(prompt)
```

---

## 8. The Architecture Decision Guide

```
┌─────────────────────────────────────────────────────────────┐
│ Building a prototype, need something working fast?          │
│ Yes → Naive RAG (Stage 3D module 1 pattern)                 │
│ No ↓                                                        │
│ Need better quality, willing to add complexity?             │
│ Yes → Advanced RAG (query expansion + reranking)           │
│ No ↓                                                        │
│ Multiple query types, need to route between retrievers?      │
│ Yes → Modular RAG                                           │
│ No → Advanced RAG with context compression                 │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Identify the Stage

For each RAG system description, identify whether it's Naive, Advanced, or Modular:

1. "We embed the query, get top-5 results, and generate."
2. "We expand the query into 3 versions, retrieve from each, deduplicate, then rerank."
3. "We route factual questions to vector DB, procedural questions to runbook DB, and multi-hop questions through a knowledge graph decomposer."

### Exercise 2: HyDE vs Multi-Query

What's the difference between HyDE and multi-query expansion? When would you prefer one over the other?

### Exercise 3: Where Does It Break?

In the Naive RAG pipeline, where does each of these failure modes originate?
1. "The answer mentions a concept that wasn't in any retrieved chunk."
2. "The answer is correct but uses different terminology than the user's query."
3. "The answer is wrong because it mixed information from two unrelated chunks."

---

## Next Step

Continue to [rag-evaluation.md](./rag-evaluation.md) — measuring RAG quality with RAGAS, Trulens, and precision/recall/faithfulness metrics.
