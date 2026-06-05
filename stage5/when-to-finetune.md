---
title: "5A — When to Fine-tune"
description: Fine-tune vs prompt engineering vs RAG — the decision framework for when training is the right answer
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, decision-framework, prompt-engineering, rag]
---

# 5A — When to Fine-tune

**Module:** stage5/when-to-finetune.md  
**Goal:** Know when to fine-tune instead of using prompt engineering or RAG — and when not to.  
**Prerequisites:** stage2/prompt-engineering.md, stage3/rag-architectures.md

---

## 1. The Three Levers

You have three ways to influence an LLM's behavior, in order of cost and effort:

```
┌─────────────────────────────────────────────────────────────┐
│ THE THREE LEVERS │
│                                                             │
│ 1. PROMPT ENGINEERING                          (cheapest) │
│     Change the prompt. No training. No data.               │
│     → Works when the model already knows what to do.       │
│                                                             │
│  2. RAG (Retrieval-Augmented Generation)                   │
│     Give the model your data at inference time.            │
│     → Works when the model needs your specific data.       │
│                                                             │
│  3. FINE-TUNING                                 (most expensive)│
│     Train the model on your data. Changes the weights.      │
│     → Works when the model needs to learn new behavior. │
└─────────────────────────────────────────────────────────────┘
```

Most problems should be solved at lever 1 first, then lever 2, then lever 3. Skipping ahead wastes resources. Jumping to fine-tuning when prompt engineering would work is like renting a GPU cluster to run `ls`.

---

## 2. The Decision Framework

Use this decision tree:

```
Does the model already do what you need?
│
├── YES → Can you fit it in the prompt?
│ ├── YES → PROMPT ENGINEERING
│         └── NO → RAG (if data is the bottleneck)
│
├── NO → Is the gap about missing knowledge (your data)?
│         ├── YES → RAG
│         └── NO → Is the gap about behavior/style/format?
│                  ├── YES → FINE-TUNING
│                  └── NO → Check if prompt engineering + RAG can approximate
```

---

## 3. When Prompt Engineering Is Enough

Prompt engineering is sufficient when:

```
✅ USE PROMPT ENGINEERING WHEN:
─────────────────────────────────
• The model already knows the domain (general knowledge)
• The task is explainable in a prompt (classification, summarization)
• You need fast iteration (no training cycles)
• The task is simple (few-shot is enough)
• You have no training data
• You need to support many different task types
```

**Examples:**
- "Classify this support ticket as billing, technical, or general"
- "Summarize this Kubernetes log output"
- "Explain this error message in plain English"
- "Generate a kubectl command to scale a deployment"

These are tasks the base model already knows how to do. You just need to instruct it well.

---

## 4. When RAG Is the Right Answer

RAG is the right answer when:

```
✅ USE RAG WHEN:
─────────────────────────────────
• The model needs your specific data (not general knowledge)
• Your data changes frequently (RAG is dynamic)
• You need factual accuracy on your documents
• You have a large knowledge base (>100K documents)
• You need to cite sources
• You need to serve many different document sets
• You want to avoid training cycles when data changes
```

**Examples:**
- "Answer questions about our internal runbooks"
- "Tell me about our company's Kubernetes cluster architecture"
- "What are the incident response procedures for our team?"
- "Find the relevant page in our internal wiki about PDBs"

The model knows how to answer these questions in general. RAG gives it your specific context.

---

## 5. When Fine-tuning Is Necessary

Fine-tuning is necessary when:

```
✅ USE FINE-TUNING WHEN:
─────────────────────────────────
• Prompt engineering + RAG don't achieve the needed quality
• You need consistent behavior/format that can't be prompted reliably
• The model needs to learn a specific output format or style
• You have500+ examples of the exact behavior you want
• You need the model to internalize a domain's reasoning patterns
• You want to reduce latency/cost (fine-tuned smaller model > large base model)
• You need the model to call specific tools reliably
• The task requires "how a human in this domain would think"
```

**Examples:**
- "The model must always output Kubernetes manifests in our standard format"
- "The model must refuse any request that looks like privilege escalation"
- "The model must respond in the voice/personality of our brand"
- "The model must make Kubernetes sizing decisions the way our SRE team would"
- "A fine-tuned 7B model outperforms a70B general model on our specific task"

---

## 6. The Cost Comparison

Use this table to compare costs:

| Approach | One-time Cost | Ongoing Cost | Iteration Speed | Quality Ceiling |
|----------|--------------|--------------|-----------------|----------------|
| Prompt Engineering | $0 | ~$0.50/1K prompts | Minutes | Limited by base model |
| RAG | $0-500 (vector DB) | ~$1/1K queries | Hours (index rebuild) | Limited by base model + retrieval |
| Fine-tuning | $300-3000 (training) | ~$0.20/1K tokens | Days to weeks | Can exceed base model |

**The rule:** Start with prompt engineering. Add RAG when you need data. Fine-tune only when both fail.

---

## 7. Fine-tuning vs Smaller Model

Sometimes the fine-tuning answer is: use a smaller model instead.

```
Fine-tune a large model vs Use a smaller model + prompt
─────────────────────────────────────────────────────────────────────────
Cost: $1000+ to fine-tune               Cost: $0
Time: Days to weeks                     Time: 0
Quality: Good if data is good           Quality: Limited by base model's knowledge
Maintenance: Model degrades over time   Maintenance: Just update prompts

BUT: A fine-tuned 7B model might beat a 70B general model on your specific task.
     And a fine-tuned smaller model is10x cheaper to serve.
```

**The decision:** If a fine-tuned 7B model outperforms a 70B general model on your task, fine-tune the 7B. The cost savings on inference often pay for the training within weeks.

---

## 8. The Hybrid Approach

Often the best answer is a combination:

```
RAG + Fine-tuning:
──────────────────
• Fine-tune the model to understand your domain's reasoning patterns
• Use RAG to provide the specific data for each query
• Result: model reasons like a domain expert + has your specific data

Example:
• Fine-tune on Kubernetes SRE decision patterns
• RAG provides the specific cluster state and history
• Result: model makes sizing decisions like your senior SRE
```

---

## Exercises

### Exercise 1: Decision

For each scenario, which approach?

1. "Answer questions about our internal runbooks" (1000+ documents, updated weekly)
2. "Classify this support ticket as billing/technical/general"
3. "Make Kubernetes sizing decisions the way our SRE team would"
4. "Explain this Kubernetes error in plain English"

### Exercise 2: Cost Analysis

Your product team wants to fine-tune for a new feature. You estimate:
- Prompt engineering: 70% of desired quality
- RAG: 85% of desired quality
- Fine-tuning:95% of desired quality
- Fine-tuning cost: $500 + $0.10/1K tokens inference
- Expected queries: 10K/day

Should you fine-tune? What's the break-even point?

### Exercise 3: The Trap

A colleague says: "Fine-tuning is the professional way to solve LLM problems. Prompt engineering is amateur hour."

What's the counter-argument?

---

## Next Step

Continue to [lora-and-qlora.md](./lora-and-qlora.md) — LoRA intuition, rank/alpha, and why it makes fine-tuning affordable.
