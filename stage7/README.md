---
title: "Stage 7 — Inference& Serving"
description: Curriculum stage 7 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-7]
---

# Stage 7 — Inference & Serving

**Goal:** Serve LLMs in production — self-hosted with vLLM/TGI, quantized models, batched inference, and high-availability deployments.

You can build an LLM application, but someone has to keep it running at 3 AM when the GPU node goes down. Stage 7 is that someone.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **vLLM, TGI, and Serving Architectures** | How inference servers work, PagedAttention, distributed serving | Can deploy a model on vLLM with proper architecture |
| **Quantization for Production** | INT8, INT4, AWQ, GPTQ, GGUF — making models smaller | Can quantize a model and measure quality vs size tradeoff |
| **Batching, Caching, and Performance** | Continuous batching, KV cache, prefix caching, speculative decoding | Can optimize throughput for a given hardware setup |
| **Local vs API Deployment** | Self-hosted vs API cost, latency, privacy tradeoffs | Can make the right deployment decision for a use case |
| **Model Registries and Versioning** | Model cards, versioning, lifecycle management | Can register and version models with proper metadata |
| **Canary, Shadow, and A/B Deployments** | Safe model rollout with traffic splitting and rollback | Can deploy a new model version without downtime |
| **Autoscaling and High Availability** | KEDA, HPA, queue management, graceful degradation | Can build an HA LLM serving deployment |

---

## Why These Matter

Your application is only as reliable as your serving infrastructure. A model that takes 10 seconds per response or goes down when a GPU fails isn't a production system — it's a science project.

Stage 7 makes it production.

---

## How Stage 7 Connects to Stage 8 (MLOps Pipeline)

```
Stage 7: "The model is running reliably"
Stage 8: "We can train new versions and improve it"

Serving (Stage 7) → Model registry (Stage 8)
Deployment (Stage 7) → CI/CD pipeline (Stage 8)
Evaluation (Stage 7) → Automated eval framework (Stage 8)
```

---

## What Comes Next

After completing Stage 7, you can serve any open-source LLM reliably. Stage 8 then shows you how to train and improve those models systematically.

---

## Quick Reference

- **vLLM** — PagedAttention, continuous batching, best throughput
- **TGI** — HuggingFace's inference server, easy deployment
- **AWQ/GPTQ/GGUF** — Quantization formats for different use cases
- **KEDA** — Event-driven autoscaling based on queue depth
- **PagedAttention** — Virtual memory management for KV cache

---

## Status

- [x] vLLM, TGI, and Serving Architectures
- [x] Quantization for Production
- [x] Batching, Caching, and Performance
- [x] Local vs API Deployment
- [x] Model Registries and Versioning
- [x] Canary, Shadow, and A/B Deployments
- [x] Autoscaling and High Availability
