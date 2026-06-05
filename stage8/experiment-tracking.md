---
title: "8B — Experiment Tracking"
description: Tracking training experiments — MLflow, W&B, hyperparameters, metrics, and building an experiment flywheel
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, experiment-tracking, mlflow, wandb, weights-and-biases, hyperparameters]
---

# 8B — Experiment Tracking

**Module:** stage8/experiment-tracking.md  
**Goal:** Track every training experiment systematically — hyperparameters, metrics, artifacts, and comparison.  
**Prerequisites:** stage8/data-management-llm-training.md

---

## 1. Why Experiment Tracking Matters

Without tracking: "I think this training run was better... was it the learning rate or the data?"

With tracking: `wandb.compare([run1, run2])` → exact metrics, exact config, exact data.

```
┌─────────────────────────────────────────────────────────────┐
│ EXPERIMENT TRACKING CATCHES:                               │
│                                                             │
│  "Which learning rate was best?" → Query all runs, sort by val_loss │
│  "Did the new data help?" → Compare runs with old vs new data │
│  "When did quality start degrading?" → Timeline chart │
│  "What changed between v1 and v2?" → Exact config diff │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. MLflow Tracking

```python
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("k8s-sre-finetuning")

# Log a training run
with mlflow.start_run(run_name="lora-q4-baseline-v1"):
    # Log parameters
    mlflow.log_params({
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "lora_rank": 16,
        "lora_alpha": 32,
        "learning_rate": 2e-4,
        "batch_size": 4,
        "epochs": 3,
        "warmup_steps": 100,
        "dataset": "runbooks-v2.3",
    })

    # Log metrics during training
    for step, metrics in enumerate(training_loop):
        mlflow.log_metrics({
            "train_loss": metrics["train_loss"],
            "val_loss": metrics["val_loss"],
            "grad norm": metrics["grad_norm"],
            "tokens/sec": metrics["throughput"],
        }, step=step)

    # Log artifacts
    mlflow.log_artifact("output/lora_adapter/")
    mlflow.log_artifact("output/eval_results.json")

    # Log model
    mlflow.transformers.log_model(
        model=model,
        artifact_path="model",
        config=model.config
    )
```

---

## 3. Weights & Biases (W&B)

```python
import wandb

wandb.init(
    project="k8s-sre-finetuning",
    name="lora-q4-baseline-v1",
    config={
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "lora_rank": 16,
        "learning_rate": 2e-4,
        "batch_size": 4,
    }
)

# Log metrics
wandb.log({
    "train_loss": 0.23,
    "val_loss": 0.31,
    "hallucination_rate": 0.02,
    "safety_score": 4.7,
})

# Watch model for gradient analysis
wandb.watch(model, log_freq=100)

# Log table of eval results
wandb.log({
    "eval_table": wandb.Table(
        columns=["query", "expected", "actual", "score"],
        data=[
            ["What is a PDB?", "minAvailable...", result["response"], 0.85],
        ]
    )
})
```

---

## 4. Comparing Experiments

```python
# MLflow: compare runs
client = MlflowClient()
runs = client.search_runs(
    experiment_ids=["1"],
    order_by=["metrics.val_loss ASC"],
    max_results=10
)

for run in runs:
    print(f"Run: {run.info.run_name}")
    print(f"  Val Loss: {run.data.metrics['val_loss']:.4f}")
    print(f"  LR: {run.data.params['learning_rate']}")
    print(f"  LoRA Rank: {run.data.params['lora_rank']}")
```

```python
# W&B: compare runs programmatically
api = wandb.Api()
runs = api.runs("your-project", {"order": "-val_loss"})

for run in runs[:10]:
    print(f"Run: {run.name}")
    print(f"  Val Loss: {run.summary['val_loss']:.4f}")
    print(f"  Config: {run.config}")
```

---

## 5. Hyperparameter Search

```python
# Automated hyperparameter search
from itertools import product

param_grid = {
    "lora_rank": [8, 16, 32],
    "lora_alpha": [16, 32, 64],
    "learning_rate": [1e-4, 2e-4, 3e-4],
    "batch_size": [2, 4, 8],
}

# W&B Sweeps for automated search
sweep_config = {
    "method": "bayes",
    "metric": {"goal": "minimize", "name": "val_loss"},
    "parameters": {
        "lora_rank": {"values": [8, 16, 32]},
        "learning_rate": {"values": [1e-4, 2e-4, 3e-4]},
    }
}

sweep_id = wandb.sweep(sweep_config, project="k8s-sre-finetuning")

# Agent that runs training with these params
def train_agent(config):
    wandb.init()
    results = train_finetune(
        lora_rank=config["lora_rank"],
        learning_rate=config["learning_rate"],
    )
    wandb.log(results)
```

---

## 6. Experiment Flywheel

```
┌─────────────────────────────────────────────────────────────┐
│ EXPERIMENT FLYWHEEL                                         │
│                                                             │
│  1. RUN EXPERIMENT → Log params, metrics, artifacts        │
│  2. COMPARE RESULTS → Find best runs                      │
│  3. ANALYZE FAILURES → Understand what went wrong         │
│  4. HYPOTHESIZE → New idea for improvement                │
│  5. NEXT EXPERIMENT → Back to step 1                      │
│                                                             │
│  Each iteration improves the model.                        │
│  Experiment tracking makes iteration systematic.          │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: MLflow Setup

Set up MLflow tracking for a fine-tuning run. Log all hyperparameters, metrics, and the final model artifact.

### Exercise 2: W&B Sweep

Create a W&B sweep that searches over learning rate and LoRA rank. Run 10 trials and report the best configuration.

### Exercise 3: Experiment Comparison Dashboard

Build a script that queries all runs from the last week, computes summary statistics, and generates a comparison table.

---

## Next Step

Continue to [finetuning-pipelines-orchestration.md](./finetuning-pipelines-orchestration.md) — orchestrating fine-tuning workflows with LoRA/QLoRA.
