---
title: "Stage 3 — RAG Pipelines"
description: Curriculum stage 3 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-3]
---

# Stage 3 — RAG Pipelines

**Goal:** Build the skill of grounding LLM responses in your own data. This is the most common production LLM pattern.

RAG (Retrieval-Augmented Generation) is how you make an LLM answer questions about things it wasn't trained on — your internal docs, your codebase, your knowledge base. It's the difference between an LLM that knows general information and one that knows *your* information.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **Retrieval Fundamentals** | Dense vs sparse retrieval, BM25 — how search works under the hood | Can explain why vector search finds "semantically similar" results |
| **Embedding Models** | OpenAI ada, Cohere, sentence-transformers, local | Can choose the right embedding model for a given domain |
| **Vector Databases** | Pinecone, Weaviate, Qdrant, Chroma, pgvector | Can set up a vector DB and run a basic CRUD pipeline |
| **Chunking Strategies** | Fixed-size, semantic, recursive, overlap | Can choose the right chunking strategy for a given document type |
| **Hybrid Search** | Combining dense + sparse for better recall | Can implement hybrid search and measure its improvement |
| **Re-ranking** | Cross-encoders, ColBERT — improving initial retrieval | Can apply a re-ranker to improve top-K results |
| **Evaluation Metrics** | Hit@K, MRR, NDCG, RAG faithfulness, answer relevance | Can evaluate a RAG pipeline with proper metrics |
| **End-to-End RAG** | Ingestion + query pipeline with working code | Can build a complete RAG pipeline from scratch |

---

## Why These Matter

RAG is the workhorse of production LLM applications. Most enterprise AI use cases — internal chatbots, document Q&A, knowledge base search — are RAG pipelines. The retrieval quality determines the answer quality. If you retrieve the wrong chunks, no prompt engineering can fix it.

The DevOps parallel: RAG is like a log aggregation pipeline. You ingest (collect docs), parse (chunk), index (embed), store (vector DB), query (search), and present (generate). Same observability mindset, same reliability discipline.

---

## How Stage 3 Connects to Stage 4 (Agentic AI)

```
Stage 3: "The LLM answers questions from my documents"
Stage 4: "The LLM takes actions based on those answers"

RAG retrieval (Stage 3) → Agent memory / knowledge source (Stage 4)
Chunking (Stage 3) → Context preparation for agent reasoning (Stage 4)
Vector DB (Stage 3) → Long-term memory store for agents (Stage 4)
```

Agents use RAG as their knowledge backbone. A research agent retrieves context before acting. A coding agent retrieves documentation before writing code. Stage 3's skills transfer directly.

---

## What Comes Next

After completing Stage 3, you will have built a complete RAG pipeline from document ingestion to answer generation. Stage 4 then shows you how to build agents that use RAG as part of a larger reasoning and action loop.

---

## Quick Reference

- **RAG** — Retrieval-Augmented Generation: retrieve relevant docs, then generate from them
- **Embedding** — convert text to a vector for similarity search
- **Chunk** — a piece of a document, split for embedding
- **Hit@K** — is the right answer in the top K retrieved results?
- **MRR** — Mean Reciprocal Rank: how high is the right answer on average?
- **Hybrid search** — combining vector (semantic) and keyword (BM25) search

---

## Status

- [ ] Retrieval Fundamentals
- [ ] Embedding Models
- [ ] Vector Databases
- [ ] Chunking Strategies
- [ ] Hybrid Search
- [ ] Re-ranking
- [ ] Evaluation Metrics
- [ ] End-to-End RAG
