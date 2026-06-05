---
title: "3G — Production RAG Patterns"
description: Caching, fallback strategies, guardrails, multi-tenant isolation, and scaling RAG for production
author: darshan
created: 2026-06-05
tags: [stage-3, rag, production, caching, guardrails, multi-tenant, scaling, fallback]
---

# 3G — Production RAG Patterns

**Module:** stage3/production-rag-patterns.md  
**Goal:** Make RAG reliable in production — caching, guardrails, fallbacks, and scaling.  
**Prerequisites:** stage3/hybrid-search.md

---

## 1. The Production Gap

A RAG demo works. Production RAG is a different problem:

```
Demo RAG:                     Production RAG:
───────────────────── ──────────────────────────────
User: "How do I..." User: "How do I..."
✓ Immediate context           ✓ Context retrieval< 200ms
✓ Clean test data ✗ Stale embeddings (data updated)
✓ Single user                ✗ 1000 concurrent users
✓ Happy path only            ✗ Hallucination on edge cases
✓ No cost monitoring ✗ Cost spiral from failed queries
```

Production RAG needs: caching, fallbacks, guardrails, multi-tenant isolation, cost controls, and observability.

---

## 2. Retrieval Caching

The same query often repeats. Cache embeddings to avoid re-embedding:

```python
import redis
import hashlib

cache = redis.Redis(host="localhost", port=6379, db=0)

def get_cached_embedding(query: str) -> list | None:
    key = f"embedding:{hashlib.md5(query.encode()).hexdigest()}"
    cached = cache.get(key)
    if cached:
        return json.loads(cached)
    return None

def cache_embedding(query: str, embedding: list, ttl: int = 3600):
    key = f"embedding:{hashlib.md5(query.encode()).hexdigest()}"
    cache.setex(key, ttl, json.dumps(embedding))
```

**For LLM responses**, cache generated answers for identical queries:

```python
def get_cached_response(query: str, namespace: str) -> str | None:
    key = f"response:{namespace}:{hashlib.md5(query.encode()).hexdigest()}"
    return cache.get(key)

def cache_response(query: str, namespace: str, response: str, ttl: int = 300):
    key = f"response:{namespace}:{hashlib.md5(query.encode()).hexdigest()}"
    cache.setex(key, ttl, response)
```

**Cache TTL strategy:**
- Embeddings: long TTL (hours to days) — documents don't change often
- LLM responses: short TTL (minutes) — freshness matters
- User-specific context: no caching (each user has different context)

---

## 3. Fallback Strategies

When retrieval fails, have a plan:

```python
def rag_with_fallback(query: str, vector_db, llm_client) -> str:
    try:
        # Primary: RAG
        results = vector_db.query(embed(query), top_k=5)
        if results and results[0]["score"] > 0.7:
            return generate_with_context(query, results)

        # Fallback 1: Relaxed retrieval (lower threshold)
        results = vector_db.query(embed(query), top_k=10)
        if results and results[0]["score"] > 0.5:
            return generate_with_context(query, results)

        # Fallback 2: No retrieval — pure LLM
        if results and results[0]["score"] > 0.3:
            return generate_with_context_warn(query, results, "low_confidence")
        else:
            return llm_client.generate(f"Answer based on your knowledge: {query}")

    except VectorDBConnectionError:
        # Fallback 3: Direct LLM, no retrieval
        return llm_client.generate(f"Answer based on your knowledge: {query}")

    except Exception as e:
        logger.error(f"RAG pipeline failed: {e}")
        return "I'm having trouble accessing the documentation right now. Please try again."
```

**The key insight:** Define confidence thresholds and fallbacks explicitly. Don't let low-confidence retrieval silently produce bad answers.

---

## 4. Guardrails: Detecting Bad Retrieval

Before generating, check if retrieved context is actually relevant:

```python
def retrieval_guardrail(query: str, chunks: list, threshold: float = 0.5) -> bool:
    """
    Check if retrieved chunks are relevant enough to use.
    Returns True if context is usable, False otherwise.
    """
    if not chunks:
        return False

    # LLM judges relevance
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Rate the relevance of these retrieved chunks to this query.
Score from 0 (completely irrelevant) to 1 (directly answers the query).

Query: {query}

Chunks:
{chr(10).join(chunks)}

Score:"""
        }]
    )

    score = float(response.choices[0].message.content)
    return score >= threshold
```

If the guardrail fails, trigger a fallback — don't generate from irrelevant context.

---

## 5. Stale Embedding Management

When source documents update, embeddings become stale. Manage this:

```python
# Option 1: Time-based invalidation
def get_embeddings_with_ttl(document_id: str, vector_db):
    metadata = vector_db.get_metadata(document_id)
    if metadata.get("indexed_at",0) < time.time() - 24 * 3600:
        # Re-embed if older than 24 hours
        reindex_document(document_id)
 return vector_db.get(document_id)

# Option 2: Event-driven invalidation
def on_document_updated(doc_id: str):
    """Called when a document is updated in the source system."""
    reindex_document(doc_id)  # Re-embed immediately

# Option 3: Version-based invalidation
def get_embeddings_if_current(document_id: str, vector_db, current_version: str):
    metadata = vector_db.get_metadata(document_id)
    if metadata.get("version") != current_version:
        reindex_document(document_id)
    return vector_db.get(document_id)
```

---

## 6. Multi-Tenant Isolation

In a multi-tenant system, each tenant's data must be isolated:

```python
# Namespacing in the vector database
def query_for_tenant(query: str, tenant_id: str, vector_db):
    # Filter by tenant namespace on every query
    results = vector_db.query(
        embed(query),
        top_k=10,
        filter={"tenant_id": tenant_id}  # Always filter
    )
    return results

# Embedding namespace separation
# In Pinecone: use different indexes per tenant (expensive) or filter
# In Qdrant: use payload filter on tenant_id
# In Weaviate: use tenant property in class
```

**The critical rule:** Always filter by tenant on every query. Never rely on "this tenant's data won't match other tenants' queries" — it will eventually leak.

---

## 7. Cost Management

RAG costs can spiral if you're not careful:

```python
# Monitor cost per query
def estimate_query_cost(query: str, num_chunks: int) -> float:
    embedding_cost = len(query) / 4 * 0.02 / 1_000_000  # ~0.0001 cents
    llm_input_cost = num_chunks * 500 / 1_000_000 * 5 / 1_000_000
    llm_output_cost = 500 / 1_000_000 * 15 / 1_000_000
    return embedding_cost + llm_input_cost + llm_output_cost

# Budget check before expensive queries
def check_budget(tenant_id: str, query: str, num_chunks: int = 5):
    cost = estimate_query_cost(query, num_chunks)
    tenant = get_tenant_budget(tenant_id)
    if tenant.spent_today + cost > tenant.daily_limit:
        raise BudgetExceededError(f"Daily budget exceeded for tenant {tenant_id}")
```

---

## 8. Observability: Knowing When It Breaks

```python
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

@tracer.start_as_current_span("rag_query")
def rag_query(query: str, tenant_id: str) -> str:
    span = trace.get_current_span()
    span.set_attribute("query", query[:100])  # Truncate for privacy
    span.set_attribute("tenant_id", tenant_id)

    # Embed and time it
    with tracer.start_as_current_span("embed"):
        start = time.time()
        emb = get_cached_embedding(query) or embed(query)
        span.set_attribute("embed_duration_ms", (time.time() - start) * 1000)
        span.set_attribute("cache_hit", get_cached_embedding(query) is not None)

    # Retrieve and time it
    with tracer.start_as_current_span("retrieve"):
        start = time.time()
        results = query_for_tenant(query, tenant_id, vector_db)
        span.set_attribute("retrieve_duration_ms", (time.time() - start) * 1000)
        span.set_attribute("num_results", len(results))
        span.set_attribute("top_score", results[0]["score"] if results else 0)

    # Generate
    with tracer.start_as_current_span("generate"):
        response = generate_with_context(query, results)
        span.set_attribute("response_length", len(response))

    return response
```

---

## Exercises

### Exercise 1: Fallback Design

Design a fallback chain for a production RAG system answering Kubernetes questions. What are your3 fallback levels, in order?

### Exercise 2: Cache TTL

You have two types of documents:
1. Kubernetes API reference — changes with each K8s version (quarterly)
2. Incident runbooks — updated ad-hoc when incidents happen

What different cache TTLs would you use for each? Why?

### Exercise 3: Multi-Tenant Leak

In a multi-tenant vector DB, what happens if the tenant_id filter is accidentally omitted from one query? How would you prevent this?

---

## Next Step

Continue to [knowledge-graphs-rag.md](./knowledge-graphs-rag.md) — knowledge graphs for multi-hop reasoning and structured retrieval.
