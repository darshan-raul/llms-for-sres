---
title: "5C — Dataset Preparation"
description: Curating, formatting, and filtering training data — what makes a good fine-tuning dataset
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, dataset, data-curation, data-formatting, data-quality]
---

# 5C — Dataset Preparation

**Module:** stage5/dataset-preparation.md  
**Goal:** Build a high-quality fine-tuning dataset — curation, formatting, quality filtering, and the dataset formats LLMs expect.  
**Prerequisites:** stage5/lora-and-qlora.md

---

## 1. Garbage In, Garbage Out

Fine-tuning is only as good as the data you train on. A7B model fine-tuned on 10K low-quality examples will perform worse than the base model.

```
┌─────────────────────────────────────────────────────────────┐
│ DATASET QUALITY HIERARCHY                                   │
│                                                             │
│  1.100 examples of perfect quality  >10K examples of mixed│
│  2. 500 examples of high quality     > 10K examples of okay  │
│  3. 1K examples of excellent quality > 10K examples of good │
│                                                             │
│  Rule: Quality > Quantity                                  │
│  A focused dataset of 500-2000 excellent examples           │
│  outperforms a messy dataset of 50,000 examples            │
└─────────────────────────────────────────────────────────────┘
```

The model will learn exactly what you show it. If your examples have errors, inconsistencies, or bad formatting, so will the model.

---

## 2. What Data to Collect

Good fine-tuning data has three properties:

```
┌─────────────────────────────────────────────────────────────┐
│ GOOD FINE-TUNING DATA │
│                                                             │
│ 1. DEMONSTRATES DESIRED BEHAVIOR                           │
│     The model should do X in situation Y                    │
│     → Expert examples of the task being done right │
│                                                             │
│  2. IS REPRESENTATIVE                                       │
│     Covers the distribution of real inputs                  │
│     → Don't just show easy cases                            │
│                                                             │
│  3. IS CONSISTENT │
│     Same situation → same output format                    │
│     → No contradictory examples │
└─────────────────────────────────────────────────────────────┘
```

**Sources of good data:**
- Expert demonstrations (humans doing the task correctly)
- Curated from production logs (LLM outputs that were verified as good)
- Re formatted from domain knowledge (SRE runbooks, docs → task examples)
- Synthetic generation (use a stronger model to generate training data)

---

## 3. Dataset Formats

LLMs expect data in specific formats. The three main formats:

### Chat Format (preferred for instruction tuning)

```json
{
  "messages": [
    {"role": "system", "content": "You are a Kubernetes SRE assistant..."},
    {"role": "user", "content": "How do I create a PDB for my production deployment?"},
    {"role": "assistant", "content": "A PodDisruptionBudget (PDB) limits..."}
  ]
}
```

### Instruction-Response Format

```json
{
  "instruction": "How do I create a PDB for my production deployment?",
  "input": "",
  "output": "A PodDisruptionBudget (PDB) limits how many pods..."
}
```

### Completion Format (for next-token prediction)

```json
{
  "text": "A PodDisruptionBudget (PDB) limits how many pods can be disrupted..."
}
```

**Chat format is preferred** for modern instruction-tuned models (Llama 3, Mistral, Qwen). It preserves the role structure the model was pre-trained on.

---

## 4. The Conversation Format Detail

For chat-based fine-tuning, each example is a multi-turn conversation:

```python
# Standard chat format for Llama 3 / Mistral
CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{assistant_response}<|eot_id|><|end_of_text|>"""
```

```python
def format_chat_example(system: str, user: str, assistant: str) -> str:
    return CHAT_TEMPLATE.format(
        system_prompt=system,
        user_message=user,
        assistant_response=assistant
    )

# Example
example = format_chat_example(
    system="You are a Kubernetes SRE assistant. Be concise and accurate.",
    user="What's the difference between a Deployment and a StatefulSet?",
    assistant="A Deployment is designed for stateless services..."
)
```

---

## 5. Dataset Curation Process

A systematic curation process:

```
┌─────────────────────────────────────────────────────────────┐
│ DATASET CURATION PIPELINE                                   │
│                                                             │
│  Step 1: COLLECT                                           │
│  Raw data from experts, logs, docs, synthetic generation   │
│  ↓                                                          │
│  Step 2: FILTER │
│  Remove duplicates, off-topic, low-quality                 │
│  ↓                                                          │
│  Step 3: VALIDATE                                          │
│  Check format, consistency, correctness                    │
│  ↓                                                          │
│  Step 4: LABEL/CATEGORIZE │
│  Categorize by task type, difficulty, domain               │
│  ↓                                                          │
│  Step 5: BALANCE                                           │
│  Ensure coverage across the input distribution             │
│  ↓                                                          │
│  Step 6: SPLIT                                             │
│  Train / Validation / Test splits │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. Quality Filtering

Remove problematic examples:

```python
def filter_dataset(examples: list[dict]) -> list[dict]:
    """Filter a dataset to remove low-quality examples."""
    filtered = []

    for ex in examples:
        # Skip duplicates
        if is_duplicate(ex, filtered):
            continue

        # Skip if too short (likely not substantive)
        if len(ex["messages"][-1]["content"]) < 50:
            continue

        # Skip if contains refusal patterns (we want the model to answer, not refuse)
        if contains_refusal_pattern(ex["messages"][-1]["content"]):
            continue

        # Skip if answer is wrong (if you can check)
        if ground_truth_check and not is_correct(ex):
            continue

        # Skip if the input is ambiguous
        if is_ambiguous(ex["messages"][0]["content"]):
            continue

        filtered.append(ex)

    return filtered

def is_duplicate(example: dict, existing: list[dict]) -> bool:
    """Check for near-duplicates using embedding similarity."""
    ex_emb = embed(example["messages"][-1]["content"])
    for e in existing:
        e_emb = embed(e["messages"][-1]["content"])
        if cosine_sim(ex_emb, e_emb) > 0.95:
            return True
    return False
```

---

## 7. Balancing Your Dataset

A common mistake: training on data that's all from one distribution.

```python
def analyze_distribution(dataset: list[dict]) -> dict:
    """Analyze the distribution of inputs in your dataset."""
    categories = {}
    for ex in dataset:
        # Categorize by task type (you define these)
        category = categorize(ex)
        categories[category] = categories.get(category, 0) + 1

    return categories

# Example output:
# {
#   "pdb_questions": 150, #30%
#   "scaling_questions": 100,  # 20%
#   "log_analysis": 80,      # 16%
#   "incident_response": 70,  # 14%
#   "resource_optimization": 60,  # 12%
#   "other": 40 # 8%
# }

# If "other" is too high, you need more diverse data.
# If "pdb_questions" dominates, the model will over-answer PDB questions.
```

**Balancing strategies:**
- Cap categories at a maximum (e.g., max 20% from any one category)
- Augment underrepresented categories (synthetic generation)
- Split intentionally to ensure coverage

---

## 8. Train/Validation/Test Split

Split your data before looking at it to avoid overfitting to the test set:

```python
from sklearn.model_selection import train_test_split

def split_dataset(dataset: list[dict], train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Split dataset into train/validation/test."""
    assert train_ratio + val_ratio + test_ratio == 1.0

    train, temp = train_test_split(dataset, test_size=1-train_ratio, random_state=42)
    val, test = train_test_split(temp, test_size=test_ratio/(val_ratio+test_ratio), random_state=42)

    return {
        "train": train,
        "validation": val,
        "test": test
    }

# Typical split: 80% train, 10% validation, 10% test
# Validation: used during training to monitor overfitting
# Test: held out until final evaluation
```

**Never look at test data during development.** If you do, you're overfitting to your test set.

---

## 9. Dataset Size Guidelines

| Task Type | Minimum | Good | Excellent |
|-----------|---------|------|-----------|
| Style transfer | 100 | 500 | 2000 |
| Format adherence | 200 | 1000 | 5000 |
| Domain reasoning | 500 | 2000 | 10000 |
| Tool calling | 300 | 1000 | 5000 |
| Multi-turn conversation | 200 | 1000 | 5000 |

**More data is not always better** if the additional data is lower quality. A focused dataset of 500 excellent examples outperforms 10,000 mixed-quality examples.

---

## Exercises

### Exercise 1: Format Conversion

Convert this to chat format:

```
Instruction: What kubectl command lists all pods in a namespace?
Output: kubectl get pods -n <namespace>
```

### Exercise 2: Quality Filtering

You have 5000 examples. After filtering, you have 3200. What got filtered out? How would you audit the filtering?

### Exercise 3: Distribution Analysis

Your Kubernetes SRE dataset has:
- 80% PDB-related questions
- 20% everything else

What problem does this cause? How do you fix it?

---

## Next Step

Continue to [training-pipeline.md](./training-pipeline.md) — the full training loop, monitoring, and evaluation.
