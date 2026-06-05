---
title: "Stage 8 — MLOps Pipeline & CI/CD"
description: Curriculum stage 8 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-8]
---

# Stage 8 — MLOps Pipeline & CI/CD

**Goal:** Build the pipeline that trains, evaluates, and improves LLM systems systematically — data versioning, experiment tracking, automated testing, and continuous deployment.

A model that works today but you can't retrain tomorrow is a liability. Stage 8 builds the pipeline that makes improvement systematic.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **Data Management for LLM Training** | Dataset versioning, quality filtering, data lineage | Can build a reproducible data pipeline with DVC |
| **Experiment Tracking** | MLflow, W&B — tracking every training run | Can log experiments and compare results systematically |
| **Fine-tuning Pipelines and Orchestration** | LoRA/QLoRA training loops, checkpointing, Prefect | Can run a full fine-tuning pipeline with automation |
| **Prompt Versioning and A/B Testing** | Prompt registry, gradual rollout, traffic splitting | Can systematically improve prompts with measurable results |
| **CI/CD for AI — Quality Gates** | GitHub Actions, automated eval on PR, merge queues | Can build a CI/CD pipeline that catches regressions |
| **Automated Evaluation Frameworks** | Comprehensive eval suites, LLM-as-judge, regression detection | Can build an eval framework that runs automatically |
| **Model Retirement and Rollback** | Deprecation, archival, rollback procedures | Can retire old models safely with rollback capability |

---

## Why These Matter

DevOps gave us CI/CD — the ability to ship code changes with confidence. AI/ML needed the same discipline. Stage 8 applies it: version your prompts like code, test every change against an eval suite, and improve systematically.

---

## How Stage 8 Connects to Stage 9 (Operations)

```
Stage 8: "We can build and improve models"
Stage 9: "We can operate them reliably"

Pipeline (Stage 8) → Observability (Stage 9)
Eval framework (Stage 8) → SLOs and alerting (Stage 9)
Model versioning (Stage 8) → Rollback procedures (Stage 9)
```

---

## What Comes Next

After completing Stage 8, you have a full MLOps pipeline. Stage 9 then shows you how to operate these systems reliably — cost management, security, incident response, and SLOs.

---

## Quick Reference

- **DVC** — Data versioning for ML datasets
- **MLflow / W&B** — Experiment tracking
- **Prefect** — Pipeline orchestration
- **LLM-as-judge** — Using a stronger model to evaluate outputs
- **Quality gates** — Automated checks before deployment

---

## Status

- [x] Data Management for LLM Training
- [x] Experiment Tracking
- [x] Fine-tuning Pipelines and Orchestration
- [x] Prompt Versioning and A/B Testing
- [x] CI/CD for AI — Quality Gates
- [x] Automated Evaluation Frameworks
- [x] Model Retirement and Rollback
