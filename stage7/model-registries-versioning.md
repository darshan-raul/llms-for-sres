---
title: "7E — Model Registries and Versioning"
description: Managing the model lifecycle — registries, versioning strategies, model cards, and metadata management
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, model-registry, versioning, model-card, mlflow, weights-and-biases]
---

# 7E — Model Registries and Versioning

**Module:** stage7/model-registries-versioning.md  
**Goal:** Manage model versions systematically — from experiment tracking to production promotion.  
**Prerequisites:** stage7/local-vs-api-deployment.md

---

## 1. Why Model Versioning Matters

Your code is versioned. Your prompts should be too:

```
┌─────────────────────────────────────────────────────────────┐
│ MODEL VERSIONING PROBLEM │
│                                                             │
│  Version1.0: "Explain Kubernetes" → good answer           │
│  Version 1.1: Prompt tweaked │
│  Version 1.2: Fine-tuned on domain data │
│  Version 1.3: New model (Llama 3.1)                       │
│                                                             │
│  Questions without versioning:                            │
│  → Which version is in production?                        │
│  → Can we roll back? │
│  → What changed between v1.1 and v1.2?                   │
│  → Which version performs best on our eval suite?         │
└─────────────────────────────────────────────────────────────┘
```

Model versioning answers these questions.

---

## 2. Model Registry

A model registry is a centralized store for model versions:

```python
# MLflow Model Registry
import mlflow

# Register a new model version
model_uri = "runs:/abc123/model"
model_name = "k8s-sre-assistant"

registered_model = mlflow.register_model(model_uri, model_name)

# This creates:
# Name: k8s-sre-assistant
# Version: 1
# Stage: None (staging)
# Metadata: run_id, user, timestamp
```

```python
# Transition model through stages
client = mlflow.MlflowClient()

client.transition_model_version(
    name="k8s-sre-assistant",
    version=1,
    stage="Staging"
)

# Promote to production
client.transition_model_version(
    name="k8s-sre-assistant",
    version=1,
    stage="Production"
)

# Archive old production version
client.transition_model_version(
    name="k8s-sre-assistant",
    version=0,
    stage="Archived"
)
```

---

## 3. Model Cards

Model cards document everything about a model:

```markdown
# Model Card: k8s-sre-assistant v2.1

## Overview
- **Model**: Llama-3.1-8B-Instruct
- **Base Model**: meta-llama/Llama-3.1-8B-Instruct
- **Fine-tuning**: QLoRA on Kubernetes runbooks
- **Version**: 2.1.0
- **Created**: 2026-06-01
- **Author**: darshan

## Performance
| Metric | Score |
|--------|-------|
| SRE Eval Suite |87% |
| Hallucination Rate | 2.3% |
| Safety Score | 4.8/5 |

## Training Data
- Kubernetes documentation (official)
- 500 annotated runbooks from internal KB
- 1000 synthetic (model-generated) Q&A pairs

## Limitations
- May hallucinate on very recent Kubernetes features
- Best for k8s 1.28+, less accurate on older versions

## Deployment
- Format: AWQ INT4
- Memory: 4GB GPU
- Throughput: 800 tokens/sec (A100)
```

---

## 4. Versioning with DVC

For larger models, DVC handles the file storage:

```bash
# Track model files with DVC
dvc init
dvc add models/k8s-assistant-v2.1.awq

# Push to remote storage
dvc push remote storage -r s3://bucket/models

# Tag the version
git tag -a k8s-assistant-v2.1 -m "Fine-tuned on Kubernetes runbooks"
git push origin k8s-assistant-v2.1
```

```yaml
# dvc.yaml — defines the pipeline
stages:
  train:
    cmd: python train.py
    deps:
      - data/
      - train.py
    params:
      - model.lr
      - model.epochs
    outs:
      - models/k8s-assistant-v2.1.awq
    metrics:
      - metrics.json:
          cache: false
```

---

## 5. Model Version Metadata

Track essential metadata for each version:

```python
from dataclasses import dataclass
from datetime import datetime

@dataclass
class ModelVersion:
    version_id: str
    model_name: str
    base_model: str
    format: str              # FP16, INT8, AWQ, etc.
    quantization: str        # Quantization method used
    training_data: list[str]  # Dataset names/versions
    eval_scores: dict        # Performance on eval suite
    hallucination_rate: float
    safety_score: float
    created_at: datetime
    created_by: str
    artifacts: dict          # S3/GCS paths to model files
    config: dict            # Full model config

    def to_dict(self) -> dict:
        return {
            "version_id": self.version_id,
            "model_name": self.model_name,
            "base_model": self.base_model,
            "format": self.format,
            "quantization": self.quantization,
            "training_data": self.training_data,
            "eval_scores": self.eval_scores,
            "hallucination_rate": self.hallucination_rate,
            "safety_score": self.safety_score,
            "created_at": self.created_at.isoformat(),
            "created_by": self.created_by,
            "artifacts": self.artifacts,
            "config": self.config,
        }
```

---

## 6. Model Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│ MODEL LIFECYCLE                                             │
│                                                             │
│  Experiment → Staging → Production → Archived              │
│                                                             │
│  Experiment:                                               │
│  → Model being trained/tuned                              │
│  → Not deployed anywhere                                  │
│                                                             │
│  Staging:                                                  │
│  → Deployed for testing                                   │
│  → Shadow mode (parallel with production)                │
│  → Canary traffic (small %)                               │
│                                                             │
│  Production:                                              │
│  → Serving live traffic                                   │
│  → Being monitored for quality                           │
│                                                             │
│  Archived:                                                │
│  → No longer serving traffic                             │
│  → Preserved for rollback                                 │
│  → Eventually deleted or replaced                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Model Registry Setup

Set up an MLflow model registry. Register your fine-tuned model with a model card, eval scores, and training data metadata.

### Exercise 2: Version Comparison

Build a script that compares two model versions — load both, run the same eval suite, and report which performs better.

### Exercise 3: Rollback Plan

Design a rollback plan for a production model. What steps do you take if a new model version starts hallucinating more?

---

## Next Step

Continue to [canary-shadow-ab-deployments.md](./canary-shadow-ab-deployments.md) — deploying new models safely with canary, shadow, and A/B testing strategies.
