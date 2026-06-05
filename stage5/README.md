---
title: "Stage 5 — Fine-tuning"
description: Curriculum stage 5 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-5]
---

# Stage 5 — Fine-tuning

**Goal:** Learn when to train instead of prompt — and how to do it without renting a GPU cluster.

Prompt engineering gets you far. RAG gets you further. But sometimes you need the model to learn a specific style, format, or task that no prompt can reliably enforce. That's when you fine-tune.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **When to Fine-tune** | Fine-tune vs prompt engineering vs RAG — the decision framework | Can make the right call for a given problem |
| **Dataset Preparation** | Instruction tuning data, preference pairs, DPO | Can curate a high-quality fine-tuning dataset |
| **LoRA & QLoRA** | Rank, alpha, target modules — the mental model without the math | Can explain LoRA to a colleague and configure one |
| **Training Infrastructure** | GPU memory requirements, distributed training, cloud GPUs | Can estimate GPU requirements for a given model |
| **Evaluation & Benchmarks** | MMLU, GSM8K, custom evals, golden datasets | Can evaluate a fine-tuned model against baseline |
| **Production Fine-tuning Pipeline** | Data curation → training → evaluation → deployment | Can run a complete fine-tuning pipeline |

---

## Why These Matter

Fine-tuning is like customizing a SIEM rule set — you start with a baseline (pre-trained model), add your domain-specific knowledge (training data), and tune until the signal-to-noise is right. Done wrong, it's expensive and makes things worse. Done right, it's the difference between a generic model and an expert one.

The key insight: most problems don't need fine-tuning. Start with prompting and RAG. Know when to escalate. Stage 5 gives you that judgment.

---

## How Stage 5 Connects to Stage 6 (Application Development)

```
Stage 5: "We trained a specialized model"
Stage 6: "We deploy that model in an application"

Fine-tuned model (Stage 5) → Drop-in replacement in LangChain/vLLM (Stage 6)
LoRA adapters (Stage 5) → Hot-swappable task-specific adapters (Stage 6)
```

A fine-tuned model is just a model. Stage 6 shows you how to build applications around it.

---

## What Comes Next

After completing Stage 5, you will know when fine-tuning is the right approach and how to execute it. Stage 6 then shows you how to build production applications that use fine-tuned models.

---

## Quick Reference

- **Fine-tuning** — continued training on a domain-specific dataset
- **LoRA** — Low-Rank Adaptation: fine-tune a small set of adapter matrices instead of full weights
- **QLoRA** — Quantized LoRA: quantize the base model, fine-tune adapters
- **Instruction tuning** — training on input-output pairs with instructions
- **DPO** — Direct Preference Optimization: training on preference pairs

---

## Status

- [ ] When to Fine-tune
- [ ] Dataset Preparation
- [ ] LoRA & QLoRA
- [ ] Training Infrastructure
- [ ] Evaluation & Benchmarks
- [ ] Production Fine-tuning Pipeline
