---
title: "8C — Fine-tuning Pipelines and Orchestration"
description: Orchestrating fine-tuning workflows — LoRA/QLoRA pipelines, data loading, training loops, and automation
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, finetuning, lora, qlora, orchestration, pipeline, training]
---

# 8C — Fine-tuning Pipelines and Orchestration

**Module:** stage8/finetuning-pipelines-orchestration.md  
**Goal:** Build production-quality fine-tuning pipelines — reproducible, monitored, and automated.  
**Prerequisites:** stage8/experiment-tracking.md

---

## 1. The Fine-tuning Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ FINE-TUNING PIPELINE                                        │
│                                                             │
│ 1. DATA → Load and format training data                   │
│  2. MODEL → Load base model + quantization config │
│  3. TRAIN → LoRA adapter training loop                    │
│  4. EVAL → Run eval suite on checkpoint │
│  5. LOG → Record metrics to experiment tracker            │
│  6. SAVE → Save adapter weights to registry │
│  7. REGISTER → Register new version in model registry     │
└─────────────────────────────────────────────────────────────┘
```

Each step should be a separate, testable component.

---

## 2. LoRA Training Pipeline

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import mlflow

class FineTuningPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def setup(self):
        """Load model, tokenizer, and apply LoRA."""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_name"],
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config["model_name"],
            quantization_config=self.config["quantization_config"],
            device_map="auto"
        )

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config["lora_rank"],
            lora_alpha=self.config["lora_alpha"],
            lora_dropout=0.05,
            target_modules=self.config["target_modules"],
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def load_data(self):
        """Load and tokenize training data."""
        dataset = load_dataset("json", data_files=self.config["train_data"])

        def tokenize(example):
            result = self.tokenizer(
                example["text"],
                truncation=True,
                max_length=self.config["max_length"],
                padding="max_length",
            )
            result["labels"] = result["input_ids"].copy()
            return result

        return dataset.map(tokenize, batched=True)

    def train(self):
        """Run the training loop."""
        training_args = TrainingArguments(
            output_dir=self.config["output_dir"],
            num_train_epochs=self.config["epochs"],
            per_device_train_batch_size=self.config["batch_size"],
            gradient_accumulation_steps=self.config["gradient_accumulation"],
            learning_rate=self.config["learning_rate"],
            warmup_steps=self.config["warmup_steps"],
            logging_steps=10,
            save_steps=500,
            eval_steps=500,
            evaluation_strategy="steps",
            fp16=True,
            report_to="mlflow",
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            callbacks=[MLflowCallback()],
        )

        mlflow.autolog()
        self.trainer.train()

    def save_adapter(self):
        """Save the LoRA adapter."""
        adapter_path = f"{self.config['output_dir']}/adapter"
        self.model.save_pretrained(adapter_path)
        return adapter_path
```

---

## 3. Orchestration with Prefect

```python
from prefect import flow, task
import mlflow

@task
def load_data(config: dict):
    """Load and prepare training data."""
    dataset = load_dataset("json", data_files=config["train_data"])
    return dataset

@task
def setup_model(config: dict):
    """Load base model and apply LoRA."""
    model = AutoModelForCausalLM.from_pretrained(config["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    # ... apply LoRA ...
    return model, tokenizer

@task
def train_step(model, data, config: dict) -> dict:
    """One training step."""
    # ... training logic ...
    return {"train_loss": 0.23, "grad_norm": 0.5}

@task
def evaluate(model, eval_data) -> dict:
    """Run evaluation."""
    results = run_eval_suite(model, eval_data)
    return results

@task
def save_and_register(model, results: dict):
    """Save adapter and register in model registry."""
    model.save_pretrained(config["output_dir"])
    mlflow.register_model(f"{config['output_dir']}/adapter", config["model_name"])
    return results

@flow(name="k8s-sre-finetune")
def finetune_pipeline(config: dict):
    """
    Full fine-tuning pipeline with Prefect orchestration.
    """
    with mlflow.start_run(run_name=config["run_name"]):
        dataset = load_data(config)
        model, tokenizer = setup_model(config)

        for epoch in range(config["epochs"]):
            for batch in dataset["train"]:
                results = train_step(model, batch, config)
                mlflow.log_metrics(results)

            eval_results = evaluate(model, dataset["eval"])
            mlflow.log_metrics(eval_results)

            if eval_results["hallucination_rate"] > 0.05:
                raise ValueError(f"Quality gate failed: hallucination {eval_results['hallucination_rate']}")

        save_and_register(model, eval_results)
```

---

## 4. Kubernetes-backed Training

```yaml
# kubernetes/training-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: finetune-k8s-sre-v2
spec:
  ttlSecondsAfterFinished: 3600  # Clean up after 1 hour
  template:
    spec:
      containers:
      - name: trainer
        image: finetune-image:latest
        resources:
          requests:
            nvidia.com/gpu: 1
 memory: "16Gi"
          limits:
            nvidia.com/gpu: 1
            memory: "32Gi"
        env:
        - name: MLFLOW_TRACKING_URI
          valueFrom:
            configMapKeyRef:
              name: mlops-config
              key: mlflow-uri
        - name: WANDB_API_KEY
          valueFrom:
            secretKeyRef:
              name: wandb-secrets
              key: api-key
      restartPolicy: OnFailure
      nodeSelector:
        gpu-node: "true"
      tolerations:
      - key: "nvidia.com/gpu"
        operator: "Exists"
        effect: "NoSchedule"
```

---

## 5. Checkpointing and Recovery

```python
class CheckpointManager:
    """
    Save checkpoints and resume from failures.
    """
    def __init__(self, checkpoint_dir: str, max_checkpoints: int = 3):
        self.checkpoint_dir = checkpoint_dir
        self.max_checkpoints = max_checkpoints

    def save(self, model, optimizer, step: int, metrics: dict):
        """Save training checkpoint."""
        checkpoint = {
            "step": step,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
        }
        path = f"{self.checkpoint_dir}/checkpoint-{step}.pt"
        torch.save(checkpoint, path)
        self._prune_old_checkpoints()
        return path

    def load_latest(self) -> dict:
        """Load the most recent checkpoint."""
        checkpoints = glob(f"{self.checkpoint_dir}/checkpoint-*.pt")
        if not checkpoints:
            return None
        latest = max(checkpoints, key=os.path.getctime)
        return torch.load(latest)

    def _prune_old_checkpoints(self):
        """Keep only the most recent N checkpoints."""
        checkpoints = sorted(
            glob(f"{self.checkpoint_dir}/checkpoint-*.pt"),
            key=os.path.getctime,
            reverse=True
        )
        for ckpt in checkpoints[self.max_checkpoints:]:
            os.remove(ckpt)
```

---

## 6. Automated Quality Gates

```python
def run_with_quality_gates(pipeline: FineTuningPipeline, gates: dict):
    """
    Run pipeline with automated quality gates.
    """
    results = pipeline.execute()

    # Gate 1: Hallucination rate
    if results["hallucination_rate"] > gates["hallucination_rate_max"]:
        raise QualityGateError(
            f"Hallucination {results['hallucination_rate']} > {gates['hallucination_rate_max']}"
        )

    # Gate 2: Safety score
    if results["safety_score"] < gates["safety_score_min"]:
        raise QualityGateError(
            f"Safety score {results['safety_score']} < {gates['safety_score_min']}"
        )

    # Gate 3: Eval pass rate
    if results["eval_pass_rate"] < gates["eval_pass_rate_min"]:
        raise QualityGateError(
            f"Eval pass rate {results['eval_pass_rate']} < {gates['eval_pass_rate_min']}"
        )

    # All gates passed
    pipeline.register_model()
    return results
```

---

## Exercises

### Exercise 1: Pipeline Build

Build a complete LoRA fine-tuning pipeline that: (1) loads data, (2) applies LoRA, (3) trains with checkpointing, (4) runs eval, (5) saves adapter.

### Exercise 2: Kubernetes Training Job

Create a Kubernetes Job spec for running the fine-tuning pipeline on a GPU node. Include resource limits and cleanup.

### Exercise 3: Quality Gate Automation

Add automated quality gates to the pipeline that fail the run if hallucination rate exceeds 5%.

---

## Next Step

Continue to [prompt-versioning-ab-testing.md](./prompt-versioning-ab-testing.md) — systematic prompt improvement with versioning and A/B testing.
