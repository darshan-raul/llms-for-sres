---
title: "3C — Chunking Strategies"
description: How to split documents for retrieval — fixed-size, recursive, semantic, and sentence chunking
author: darshan
created: 2026-06-05
tags: [stage-3, rag, chunking, text-splitting, document-processing, retrieval-granularity]
---

# 3C — Chunking Strategies

**Module:** stage3/chunking-strategies.md  
**Goal:** Master the art of splitting documents into retrievable chunks — the single biggest factor in RAG quality.  
**Prerequisites:** stage3/vector-databases.md

---

## 1. Why Chunking Matters

Chunking is the foundation of RAG quality. Get it wrong and no amount of clever retrieval will save you.

```
Too large a chunk:    → Context dilution (irrelevant text dilutes the relevant)
Too small a chunk:    → Missing context (half a concept per chunk)
Wrong boundaries:     → Incomplete answers (concept split across chunks)
```

The chunk is what gets retrieved AND what gets fed to the LLM as context. Both retrieval and comprehension depend on having the right chunk.

---

## 2. The Basic Parameters

Every chunking strategy has two key parameters:

```python
chunk_size = 500 # characters or tokens (depends on implementation)
chunk_overlap = 50    # overlap between chunks to preserve context across boundaries
```

**Why overlap?** If a concept spans a boundary, overlap ensures the relevant part appears in at least one chunk intact.

```
Document: "PodDisruptionBudget (PDB) is a Kubernetes resource that limits
 the number of pods that can be disrupted during voluntary
 rescheduling events such as node maintenance."

Without overlap:
  Chunk 1: "PodDisruptionBudget (PDB) is a Kubernetes resource that limits"
  Chunk 2: "the number of pods that can be disrupted during voluntary"

With overlap (50 chars):
  Chunk 1: "PodDisruptionBudget (PDB) is a Kubernetes resource that limits"
  Chunk 2: "limits the number of pods that can be disrupted during voluntary"
  Chunk 2 has "limits" from chunk 1 — the concept stays connected
```

---

## 3. Chunking Strategies

### Strategy1: Fixed-Size Character Chunking

The simplest approach — split by character count:

```python
def chunk_by_chars(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap  # overlap for continuity
    return chunks
```

**Problems:**
- Splits mid-sentence, mid-concept
- No respect for semantic boundaries
- Chunks can end with incomplete thoughts

**Use when:** You don't care about quality, just need something fast.

### Strategy 2: Recursive Character Chunking

Split on paragraph breaks first, then sentences, then words — recursively falling back until chunks are small enough:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],  # try largest breaks first
    chunk_size=500,
    chunk_overlap=50,
    length_function=len  # or token counter
)

chunks = splitter.split_text(long_document)
```

**How it works:**
1. Try splitting on `\n\n` (paragraphs) → if chunks too large, try next separator
2. Try splitting on `\n` (lines) → if still too large, try next
3. Try splitting on `. ` (sentences)
4. Fall back to individual words

**Result:** Chunks respect semantic boundaries as much as possible within size constraints.

**Best default for most RAG pipelines.**

### Strategy 3: Semantic Chunking (Sentence-Based)

Group sentences by semantic similarity rather than fixed size:

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

# Create chunks where each chunk is semantically coherent
chunker = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    threshold=0.7  # similarity threshold for splitting
)

chunks = chunker.split_text(document)
```

**How it works:**
1. Split into sentences
2. Start building a chunk with sentence 1
3. Add sentence 2 — if it changes topic too much (low similarity to chunk), start a new chunk
4. Repeat

**Result:** Each chunk is a single coherent thought. Chunks end at topic boundaries.

### Strategy 4: Document Structure-Aware Chunking

For structured documents (Markdown, JSON, code), use the structure:

```python
from langchain.text_splitter import MarkdownTextSplitter

splitter = MarkdownTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(markdown_document)
```

This splits on Markdown headers (H1, H2, H3, etc.) first — preserving the document's logical structure.

**For Kubernetes YAML docs:**
```python
# Split on YAML document boundaries (---)
splitter = RecursiveTextSplitter(
    separators=["---", "\n---", "---"],
    chunk_size=2000,  # YAML docs can be larger
    chunk_overlap=100
)
chunks = splitter.split_text(yaml_content)
```

---

## 4. Choosing Chunk Size

| Chunk Size | Best For | Problems |
|-----------|---------|---------|
| 100-200 tokens | Precise retrieval, many small facts | Missing context, too many chunks |
| 300-500 tokens | Balanced, general purpose | May split concepts |
| 500-1000 tokens | Code, structured docs | Context dilution |
| 1000+ tokens | Long-form reasoning | Hard to retrieve accurately |

**The practical default:** 300-500 tokens for general text. 500-1000 for code or structured YAML.

**The real answer:** Test with your actual data. Run retrieval evaluation (see module 3E) with different chunk sizes and measure quality.

---

## 5. Chunking for Different Document Types

### Kubernetes YAML Manifests

```python
# Each YAML document (separated by ---) is a logical unit
# Should NOT be split further — a Deployment is a Deployment
# Splitting a Deployment breaks it

yaml_chunks = split_by_yaml_documents(manifest_file)
# Each chunk = one Deployment, one Service, one ConfigMap, etc.
```

### Kubernetes Runbook / Documentation

```python
# Headers are logical sections — keep them together
# Split on ## headers, not on paragraphs
splitter = MarkdownTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_text(runbook_markdown)
```

### Code Files

```python
from langchain.text_splitter import Language

# Split by function/class boundaries — each function is a unit
splitter = RecursiveTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_text(code_file)
```

---

## 6. Metadata: The Critical Complement

Every chunk should carry metadata about where it came from:

```python
chunks_with_metadata = []
for doc in documents:
    doc_chunks = splitter.split_text(doc.content)
    for i, chunk in enumerate(doc_chunks):
        chunks_with_metadata.append({
            "text": chunk,
            "metadata": {
                "source": doc.source,           # "kubernetes-concepts.md"
                "section": doc.section,         # "PodDisruptionBudget"
                "namespace": doc.namespace,     # "production"
                "version": doc.version,         # "1.28"
                "chunk_index": i,              # position in original doc
                "total_chunks": len(doc_chunks) # for context
            }
        })
```

This metadata enables **filtered retrieval** — you can ask for chunks from a specific namespace or version.

---

## 7. Parent Document Retrieval: Two-Stage Chunking

For complex documents, use **two-stage chunking** — small chunks for retrieval, larger chunks for context:

```
Stage 1: Chunk into small units (200 tokens each)
 → Embed and store in vector DB
         → These are what gets retrieved

Stage 2: Group small chunks into parent chunks (800 tokens each)
         → Store parent chunks in a document store (Postgres, S3, etc.)

At query time:
  1. Retrieve top-K small chunks by vector similarity
  2. Fetch the parent chunk containing each small chunk
  3. Feed parent chunks to LLM (with more complete context)
```

```python
# Small chunks for retrieval (indexed in vector DB)
small_chunks = split(manifest, chunk_size=200)

# Parent chunks for context (stored in document DB)
parent_chunks = split(manifest, chunk_size=800)

# At query time
retrieved_small = vector_db.query(query_embedding, top_k=5)
parent_ids = [small.parent_id for small in retrieved_small]
parent_chunks = doc_db.get_by_ids(parent_ids)
```

---

## Exercises

### Exercise 1: Chunk Size Decision

You have two document types:
1. Kubernetes API reference — dense, factual, each concept is self-contained
2. Incident postmortems — narrative, causal chains span multiple paragraphs

What chunk sizes would you use for each? Why?

### Exercise 2: Boundary Problem

A Kubernetes concept is explained over three paragraphs. Paragraph 1 defines PDB, paragraph 2 explains behavior during disruptions, paragraph 3 gives an example YAML.

If you chunk by paragraph, what goes wrong? How would you fix it?

### Exercise 3: Metadata Design

Design metadata fields for a RAG system containing Kubernetes runbooks. What would you want to filter on at query time?

---

## Next Step

Continue to [rag-architectures.md](./rag-architectures.md) — Naive RAG, Advanced RAG, and Modular RAG patterns.
