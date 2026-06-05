---
title: "3E — RAG Evaluation"
description: RAGAS, Trulens, precision, recall, faithfulness — measuring retrieval and generation quality
author: darshan
created: 2026-06-05
tags: [stage-3, rag, evaluation, ragas, trulens, precision, recall, faithfulness, metrics]
---

# 3E — RAG Evaluation

**Module:** stage3/rag-evaluation.md  
**Goal:** Build a measurement framework for RAG quality — retrieval metrics, generation metrics, and pipeline-level scores.  
**Prerequisites:** stage3/rag-architectures.md

---

## 1. Why RAG Evaluation Is Hard

RAG has two failure modes that are hard to distinguish without measurement:

```
Retrieval failure:  Relevant documents not retrieved → generation has gaps
Generation failure: Right documents retrieved → model hallucinates or ignores context
```

Without evaluation, you can't tell which one you're dealing with — and you can't measure if your changes make things better or worse.

---

## 2. The RAG Evaluation Framework

RAG quality decomposes into two parts, each with sub-metrics:

```
┌─────────────────────────────────────────────────────────────┐
│                    RAG QUALITY                              │
│ │
│  RETRIEVAL QUALITY          GENERATION QUALITY              │
│  ├── Context Precision     ├── Faithfulness                 │
│  ├── Context Recall        ├── Answer Relevance             │
│  ├── Context Relevance    ├── Answer Correctness           │
│  └── Retrieval Hit Rate   └── Hallucination Rate           │
└─────────────────────────────────────────────────────────────┘
```

### Retrieval Metrics

**Context Precision:** Are the retrieved chunks actually relevant to the query?

```python
def context_precision(query: str, retrieved_chunks: list, relevant_chunk_ids: set) -> float:
    """
    For each retrieved chunk, is it in the relevant set?
    Weight by position (earlier relevant chunks = higher score)
    """
    hits = 0
    total = 0
    for i, chunk in enumerate(retrieved_chunks):
        if chunk["id"] in relevant_chunk_ids:
            hits += 1 / (i + 1)  # position weighting
        total += 1

    return hits / total if total > 0 else 0
```

**Context Recall:** Did we retrieve ALL the relevant chunks?

```python
def context_recall(retrieved_chunks: list, relevant_chunk_ids: set) -> float:
    """
    What fraction of relevant chunks did we retrieve?
    """
    retrieved_relevant = sum(1 for c in retrieved_chunks if c["id"] in relevant_chunk_ids)
    total_relevant = len(relevant_chunk_ids)

    return retrieved_relevant / total_relevant if total_relevant > 0 else 0
```

**Context Relevance:** Are the retrieved chunks relevant AND not full of noise?

```python
# LLM-based relevance scoring
def context_relevance(query: str, chunk: str) -> float:
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Rate how relevant this chunk is to answering the query.
Score from 0 (completely irrelevant) to 1 (perfectly relevant).
Consider: does this chunk contain information needed to answer the query?

Query: {query}

Chunk: {chunk}

Score:"""
        }]
    )
    return float(response.choices[0].message.content)
```

### Generation Metrics

**Faithfulness:** Does the generated answer stick to the retrieved context?

```python
def faithfulness(query: str, context: str, answer: str) -> float:
    """
    LLM checks: for each claim in the answer, can it be supported
    by the context? Return fraction of claims that are supported.
    """
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Given this context and answer, identify each factual claim
in the answer. For each claim, determine if it can be verified from the context.

Context: {context}

Answer: {answer}

Return a JSON array of {{"claim": "...", "supported": true/false}}."""
        }]
    )
    claims = json.loads(response.choices[0].message.content)
    supported = sum(1 for c in claims if c["supported"])
    return supported / len(claims) if claims else 0
```

**Answer Relevance:** Does the answer actually address the query?

```python
def answer_relevance(query: str, answer: str) -> float:
    """
    LLM generates sub-questions from the answer, then checks
    how many are implied by the original query.
    """
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Given this query and answer, generate 3 sub-questions
that the answer implicitly addresses.

Query: {query}
Answer: {answer}

Sub-questions:"""
        }]
    )
    # Score based on how well the sub-questions are addressed by the answer
    ...
```

---

## 3. RAGAS: The Industry Standard

**RAGAS (RAG Assessment)** is an open-source framework for evaluating RAG pipelines:

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevance,
    context_precision,
    context_recall
)

# Prepare your evaluation dataset
eval_dataset = [
    {
        "user_input": "How do I configure a PodDisruptionBudget?",
        "retrieved_contexts": [chunk1, chunk2, chunk3],
        "response": "A PodDisruptionBudget (PDB) limits the number of pods...",
        "reference": "PDB is configured via the spec field in a YAML manifest..."
    }
]

# Run evaluation
result = evaluate(eval_dataset, metrics=[
    faithfulness,
    answer_relevance,
    context_precision,
    context_recall
])

print(result)
# {
#   'faithfulness': 0.92,
#   'answer_relevance': 0.88,
#   'context_precision': 0.85,
#   'context_recall': 0.78
# }
```

RAGAS uses LLMs to score metrics — no human labels needed for most metrics (except `reference` for recall).

---

## 4. Trulens: Full Pipeline Observability

**Trulens** provides a more comprehensive observability framework:

```python
from trulens import Tru
from trulens.apps.langchain import LangChainInstrument
from trulens.providers.litellm import LiteLLM

tru = Tru()

# Wrap your RAG chain
rag_chain = (
    vector_db.as_retriever()
    | build_prompt
    | llm_client
)

# Add feedback functions
tru.add_feedback(
    provider=LiteLLM(model="gpt-4o"),
    feedbacks=[
        faithfulness,
        answer_relevance,
        context_relevance_on_relevance
    ]
)

# Run and evaluate
tru.run_and_trace(rag_chain, inputs=[eval_dataset])
```

Trulens gives you a visual dashboard of where in the chain quality degrades — which is especially useful for Modular RAG.

---

## 5. Building an Evaluation Dataset

You need ground truth data to evaluate:

```python
eval_samples = [
    {
        "user_input": "What is the default replica count for a Deployment?",
        "retrieved_contexts": [chunk_about_deployments],
        "response": "The default replica count is 1 if not specified.",
        "reference": "If replica count is not specified, it defaults to 1."
    },
    {
        "user_input": "How does HPA scale based on memory?",
        "retrieved_contexts": [chunk_about_hpa],
        "response": "HPA scales based on memory utilization...",
        "reference": "HPA can scale based on memory utilization when a memory threshold is set."
    },
    # ...50-100 samples covering different query types
]
```

**Query types to cover:**
- Factual (what is X?)
- Procedural (how do I do X?)
- Conceptual (why does X happen?)
- Multi-hop (given A and B, what is C?)
- Edge cases (what if X is missing/empty/null?)

---

## 6. The Key Insight: Retrieval vs Generation Quality

Use these diagnostic patterns to identify which component to improve:

| Symptom | Likely Problem | Fix |
|---------|---------------|-----|
| High context precision, low recall | Missing relevant documents | Improve chunking, add more documents |
| Low context precision, high recall | Too much noise retrieved | Improve retrieval ranking, filter |
| High recall, low faithfulness | Model ignores context | Better system prompt, context compression |
| Low answer relevance | Query-document mismatch | Better query expansion, reranking |

---

## Exercises

### Exercise 1: Diagnose the Problem

Your RAG pipeline scores:
- Context Precision: 0.95
- Context Recall: 0.45
- Faithfulness: 0.93
- Answer Relevance: 0.42

What's the problem? Where do you focus your debugging effort?

### Exercise 2: Build an Eval Dataset

Design 5 evaluation samples for a Kubernetes RAG system. For each, provide:
- user_input
- a realistic retrieved_contexts
- a good response
- a bad response (for contrast)

### Exercise 3: Metric Choice

A colleague says: "Context recall requires a reference answer, so it's too expensive to use."

What's the counter-argument? How would you approximate recall without human-labeled references?

---

## Next Step

Continue to [hybrid-search.md](./hybrid-search.md) — combining dense and sparse retrieval, reranking, and query expansion.
