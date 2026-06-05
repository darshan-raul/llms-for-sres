---
title: "8A — Data Management for LLM Training"
description: Training data management — versioning datasets, data pipelines, quality filtering, and DVC for LLM data
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, data-management, dataset-versioning, data-pipeline, dvc, training-data]
---

# 8A — Data Management for LLM Training

**Module:** stage8/data-management-llm-training.md  
**Goal:** Manage training data with the same rigor as code — versioning, filtering, and data lineage.  
**Prerequisites:** stage7/model-registries-versioning.md

---

## 1. Training Data Is Code

In traditional software: `git diff code.py` → see what changed.

In LLM training: `git diff training-data.jsonl` → see what changed in your model behavior.

```
┌─────────────────────────────────────────────────────────────┐
│ DATA IS THE DIFFERENCE MAKER                               │
│                                                             │
│  Same model architecture + different data = different model │
│                                                             │
│  Prompt: "Explain a PodDisruptionBudget"                  │
│                                                             │
│  Trained on K8s docs → Accurate, detailed answer │
│  Trained on random web → Confused, hallucinated answer    │
│                                                             │
│  Your data is what makes the model useful.                │
│  Treat it like source code.                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Dataset Versioning with DVC

DVC tracks large data files in Git, separate from code:

```bash
# Initialize DVC in your project
git init
dvc init

# Add your training data
dvc add data/training/runbooks.jsonl
dvc add data/validation/runbooks-eval.jsonl

# DVC creates .dvc files that ARE tracked in Git
# The actual data is in .dvc/cache/
```

```yaml
# dvc.lock — generated automatically, tracks data versions
runbooks:
  path: data/training/runbooks.jsonl
  md5: a1b2c3d4e5f6...
  size: 1048576
  hash: md5

runbooks-eval:
  path: data/validation/runbooks-eval.jsonl
  md5: b2c3d4e5f6a1...
  size: 104857
  hash: md5
```

```bash
# Track upstream data sources
dvc import-url https://kubernetes.io/docs/concepts/workloads/pods/runbooks.tar.gz

# Reproducible pipeline: data changes → retrain
dvc repro training-pipeline
```

---

## 3. Dataset Structure for Fine-tuning

Common fine-tuning dataset formats:

```json
// Chat format (multi-turn conversations)
{
  "messages": [
    {"role": "system", "content": "You are a Kubernetes SRE assistant."},
    {"role": "user", "content": "What is a PodDisruptionBudget?"},
    {"role": "assistant", "content": "A PodDisruptionBudget (PDB) is..."}
  ]
}

// Instruction format (instruction → response)
{
  "instruction": "Explain what a PodDisruptionBudget does.",
  "input": "",
  "output": "A PodDisruptionBudget (PDB) is a resource that ensures..."
}

// Completion format (prefix → completion)
{
  "text": "A PodDisruptionBudget is a resource that ensures minimum number of pods remain available during voluntary disruptions like node maintenance."
}
```

---

## 4. Data Quality Filtering

Raw data has noise. Filter it:

```python
from datapipes import Filter

class DataQualityFilter:
    """
    Filter training data for quality.
    """
    def __init__(self):
        self.min_length = 50 # Drop very short responses
        self.max_length = 4096    # Drop very long responses
        self.min_quality_score = 0.6

    def filter(self, dataset: list[dict]) -> list[dict]:
        filtered = []

        for item in dataset:
            # Length check
            if self.is_too_short(item) or self.is_too_long(item):
                continue

            # Toxicity check
            if self.has_toxic_content(item):
                continue

            # Repetition check
            if self.has_excessive_repetition(item):
                continue

            # Quality score check
            if self.get_quality_score(item) < self.min_quality_score:
                continue

            filtered.append(item)

        return filtered

    def is_too_short(self, item: dict) -> bool:
        text = item.get("output", "") or item.get("text", "")
        return len(text.split()) < self.min_length

    def is_too_long(self, item: dict) -> bool:
        text = item.get("output", "") or item.get("text", "")
        return len(text.split()) > self.max_length

    def has_toxic_content(self, item: dict) -> bool:
        # Use toxicity classifier
        text = item.get("output", "") or item.get("text", "")
        return toxicity_model.predict(text) > 0.9

    def has_excessive_repetition(self, item: dict) -> bool:
        text = item.get("output", "") or item.get("text", "")
        words = text.lower().split()
        if len(words) < 10:
            return False
        unique_ratio = len(set(words)) / len(words)
        return unique_ratio < 0.3  # More than 70% repeated words

    def get_quality_score(self, item: dict) -> float:
        # Combine multiple signals
        score = 1.0
        # Penalize if answer is cut off
        if item.get("output", "").endswith("..."):
            score *= 0.5
        # Penalize if answer doesn't match instruction
        if self.answer_mismatch(item):
            score *= 0.3
        return score
```

---

## 5. Data Pipelines

Build reproducible data processing pipelines:

```python
# data_pipeline.py
from pipeline import Pipeline, Step

pipeline = Pipeline()

pipeline.add_step(
    Step(
        name="extract",
        command="python scripts/extract_runbooks.py",
        inputs=["data/raw/runbooks.tar.gz"],
        outputs=["data/staging/runbooks.jsonl"]
    )
)

pipeline.add_step(
    Step(
        name="filter",
        command="python scripts/filter_quality.py",
        inputs=["data/staging/runbooks.jsonl"],
        outputs=["data/staging/runbooks-filtered.jsonl"]
    )
)

pipeline.add_step(
    Step(
        name="format",
        command="python scripts/format_chat.py",
        inputs=["data/staging/runbooks-filtered.jsonl"],
        outputs=["data/training/runbooks-chat.jsonl"]
    )
)

pipeline.add_step(
    Step(
        name="validate",
        command="python scripts/validate_dataset.py",
        inputs=["data/training/runbooks-chat.jsonl"],
        outputs=["data/training/runbooks-validated.jsonl"]
    )
)

# Run with dvc repro
if __name__ == "__main__":
    pipeline.run()
```

---

## 6. Data Lineage

Track where each training example came from:

```python
@dataclass
class DataPoint:
    id: str
    content: str
    source: str # Which document/file
    source_url: str         # Original URL if applicable
    extracted_at: datetime
    filtered_reason: str    # Why it was kept/filtered
    annotations: list[dict] # Human review annotations

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "source": self.source,
            "source_url": self.source_url,
            "extracted_at": self.extracted_at.isoformat(),
            "filtered_reason": self.filtered_reason,
            "annotations": self.annotations,
        }

# Build lineage tracking into your pipeline
def extract_with_lineage(raw_file: str) -> list[DataPoint]:
    data_points = []
    for i, doc in enumerate(parse(raw_file)):
        dp = DataPoint(
            id=f"{hash_file(raw_file)}-{i}",
            content=doc.text,
            source=raw_file,
            source_url=doc.url,
            extracted_at=datetime.now(),
            filtered_reason="extracted",
            annotations=[]
        )
        data_points.append(dp)
    return data_points
```

---

## Exercises

### Exercise 1: DVC Pipeline

Set up a DVC pipeline that: (1) pulls raw runbooks from a URL, (2) filters by quality, (3) formats to chat format, (4) outputs to training data.

### Exercise 2: Quality Filter

Build a quality filter that removes: (1) very short responses, (2) toxic content, (3) excessive repetition, (4) answers that don't match the instruction.

### Exercise 3: Dataset Version Comparison

Build a script that compares two dataset versions — what percentage of examples changed? What topics gained/losed coverage?

---

## Next Step

Continue to [experiment-tracking.md](./experiment-tracking.md) — tracking training experiments, hyperparameters, and results.
