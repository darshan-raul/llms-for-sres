# LLM for SREs

You're an SRE/DevOps engineer who understands infrastructure, APIs, automation, and reliability — but walk into an AI engineering conversation and terms like "embedding," "RAG," "LoRA," and "agentic" feel like buzzwords thrown around by people who've never debugged a production incident at 3am.

This repo is your bridge.

**83 files across 12 stages.** From ML fundamentals → LLM internals → prompt engineering → RAG pipelines → agentic AI → fine-tuning → application development → inference serving → vLLM internals → K8s deployment → MLOps pipeline → AIOps. Built for the engineer who already knows how to build real things — now learning to build with LLMs.

---

## The Stack

| Layer | Role |
|-------|------|
| **Python** | Primary — AI/ML ecosystem is Python-first |
| **Shell** | Infra examples, CLI tooling, process scripting |
| **Kubernetes** | LLM serving, GPU scheduling, GitOps |
| **API** | OpenAI, Anthropic, local inference endpoints |

**You already know Python and infrastructure. We use them as levers, not obstacles.**

---

## Curriculum

```
Stage 0 ........ ML Foundations Bridge
Stage 1  ........ LLM Internals (transformers, tokens, context)
Stage 2  ........ Prompt Engineering (patterns, structured output)
Stage 3  ........ RAG Pipelines (embedding, vector DB, chunking)
Stage 4  ........ Agentic AI (tool use, planning, multi-agent)
Stage 5  ........ Fine-tuning (LoRA, QLoRA, when to fine-tune)
Stage 6  ........ LLM Application Development
Stage 7  ........ Inference Fundamentals (serving, quantization, HA)
Stage 7A ....... vLLM Deep Dive (PagedAttention, batching, TP)
Stage 7B ....... LLM Inference on Kubernetes (K8s, GPU, GitOps)
Stage 8  ........ MLOps Pipeline & CI/CD (data, experiments, eval)
Stage 9  ........ Operations & Reliability (cost, security, SLOs)
```

---

## Who's It For

- SREs/DevOps engineers who want to add AI engineering to their toolkit
- Engineers who can deploy services but want to understand how to build LLM-powered ones
- People who hear "RAG pipeline" in a meeting and want to actually know what that means
- Anyone who learns best by building, not by watching

---

## Structure

```
llmforsres/
├── curriculum.md              — full agenda + checklist
├── README.md                 — this file
├── stage0/                   — ML foundations (6 modules)
├── stage1/                   — LLM internals (6 modules)
├── stage2/                   — prompt engineering (6 modules)
├── stage3/                   — RAG pipelines (9 modules)
├── stage4/                   — agentic AI (9 modules)
├── stage5/                   — fine-tuning (6 modules)
├── stage6/                   — application development (8 modules)
├── stage7/                   — inference fundamentals (7 modules)
├── stage7a/                  — vLLM deep dive (6 modules)
├── stage7b/                  — LLM inference on Kubernetes (6 modules)
├── stage8/                   — MLOps pipeline & CI/CD (7 modules)
└── stage9/                   — operations & reliability (7 modules)
```

---

## Quick Start

1. **Start with Stage 0** — if you've never formally studied ML, this is your bridge
2. **Stage 1** — understand what you're actually calling when you send a prompt
3. **Stage 2** — learn the craft of prompt engineering
4. **Stage 3** — build your first RAG pipeline
5. **Stage 4** — add agentic capabilities on top of RAG
6. **Stage 5** — learn when and how to fine-tune
7. **Stage 6** — build production AI applications
8. **Stage 7** — inference serving fundamentals
9. **Stage 7A** — go deep on vLLM internals (PagedAttention, batching, multi-node)
10. **Stage 7B** — deploy and operate LLM inference on Kubernetes
11. **Stage 8** — build the MLOps pipeline (data, experiments, CI/CD, eval)
12. **Stage 9** — operate with SRE discipline (cost, security, SLOs, incident response)

**Daily habit:** 1 concept + 1 code exercise > 1 weekend of 50 videos.

---

## The Point

LLMs are infrastructure. They have inputs, outputs, cost models, failure modes, and operational characteristics — just like a database, a message queue, or a load balancer. This curriculum teaches you to think with that same engineering discipline you already apply to production systems.

You already think in systems. This teaches you to think in AI.
