---
title: "Stage 6 — LLM Application Development"
description: Curriculum stage 6 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-6]
---

# Stage 6 — LLM Application Development

**Goal:** Build real AI-powered applications — not demos, not prototypes. Production-grade systems.

Stage 6 is where everything comes together. RAG pipelines, agents, fine-tuned models — all of it gets wired into applications with proper error handling, observability, and UX.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **LLM Application Architecture** | Patterns for structuring LLM apps — from simple API wrappers to complex multi-tier systems | Can design an architecture for a given use case |
| **API Design and UX** | Streaming, context management, error handling, and user experience for LLM products | Can build a responsive, user-friendly LLM API |
| **UI Patterns** | Chat interfaces, copilot patterns, dashboard widgets, and embedding AI into existing products | Can implement effective LLM UI patterns |
| **Multimodal LLM Apps** | Vision, audio, document understanding — building apps that see and hear | Can build an application that processes images and documents |
| **Evaluation of LLM Apps** | Automated evals, LLM-as-judge, A/B testing, quality gates | Can build an evaluation framework for production apps |
| **Safety and Red-Teaming** | Prompt injection, jailbreaks, output filtering, security patterns | Can protect an LLM application from common attacks |
| **Observability** | Tracing, metrics, logging, and debugging for LLM applications | Can instrument a production LLM app with full observability |
| **Building an End-to-End Project** | Complete Kubernetes SRE Assistant — from spec to production | Can build and deploy a complete production LLM application |

---

## Why These Matter

You've deployed applications before. You know the gap between "it works on my machine" and "it works in production." Stage 6 is where you apply that knowledge to AI applications — proper error handling, cost management, observability, and graceful degradation.

---

## How Stage 6 Connects to Stage 7 (MLOps)

```
Stage 6: "We built the application"
Stage 7: "We operationalized it"

Application (Stage 6) → Needs observability (Stage 7)
API calls (Stage 6) → Needs tracing and cost monitoring (Stage 7)
Prompt (Stage 6) → Needs versioning and A/B testing (Stage 7)
```

Stage 7 is the MLOps layer on top of Stage 6 applications.

---

## What Comes Next

After completing Stage 6, you will have built production AI applications. Stage 7 then shows you how to operate them reliably — the same way you'd operate any production service.

---

## Quick Reference

- **Streaming SSE** — Server-Sent Events for real-time token delivery
- **LLM-as-judge** — using a stronger model to evaluate outputs
- **Red-teaming** — systematic security testing of LLM applications
- **OpenTelemetry** — distributed tracing for LLM pipelines
- **Guardrails** — input/output filtering and safety checks

---

## Status

- [x] LLM Application Architecture
- [x] API Design and UX
- [x] UI Patterns
- [x] Multimodal LLM Apps
- [x] Evaluation of LLM Apps
- [x] Safety and Red-Teaming
- [x] Observability
- [x] Building an End-to-End Project
