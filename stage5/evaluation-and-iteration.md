---
title: "5E — Evaluation and Iteration"
description: Measuring fine-tuned model quality, comparing to base, and knowing when to retrain
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, evaluation, model-comparison, benchmarks, iteration]
---

# 5E — Evaluation and Iteration

**Module:** stage5/evaluation-and-iteration.md  
**Goal:** Evaluate fine-tuned models rigorously, compare to baselines, and know when to iterate vs when to ship.  
**Prerequisites:** stage5/training-pipeline.md

---

## 1. Why Evaluation Is Critical

Fine-tuning without evaluation is flying blind. You need to know:

```
┌─────────────────────────────────────────────────────────────┐
│ WHAT EVALUATION ANSWERS                                    │
│                                                             │
│  1. Is the fine-tuned model better than the base model?   │
│  2. Is the model better than prompt engineering alone?   │
│  3. Are there regressions (model got worse at something)?│
│  4. Is the model ready to ship?                           │
└─────────────────────────────────────────────────────────────┘
```

Without evaluation, you don't know if fine-tuning helped or hurt. You also don't know if you're overfitting.

---

## 2. Evaluation Metrics

### Per-example Metrics

```python
def evaluate_single(model, example: dict, tokenizer) -> dict:
    """
    Evaluate a single example.
    """
    # Run the model on the input
    input_text = example["messages"][0]["content"]
    expected_output = example["messages"][1]["content"]

    # Generate
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {
        "input": input_text,
        "expected": expected_output,
        "generated": generated,
        "exact_match": generated.strip() == expected_output.strip(),
        "semantic_similarity": cosine_sim(embed(generated), embed(expected_output)),
    }
```

### Aggregate Metrics

```python
def evaluate_dataset(model, dataset: list[dict], tokenizer) -> dict:
    """
    Evaluate the full test set.
    """
    results = [evaluate_single(model, ex, tokenizer) for ex in dataset]

    return {
        "n_examples": len(results),
        "exact_match_rate": sum(r["exact_match"] for r in results) / len(results),
        "avg_similarity": statistics.mean(r["semantic_similarity"] for r in results),
        "p95_similarity": sorted([r["semantic_similarity"] for r in results])[int(len(results) * 0.95)],
        "failures": [r for r in results if not r["exact_match"]],
    }
```

---

## 3. Comparative Evaluation: Fine-tuned vs Base

Always compare to the base model:

```python
def compare_models(base_model, fine_tuned_model, test_dataset, tokenizer) -> dict:
    """
    Compare base model vs fine-tuned model on the same test set.
    """
    base_results = evaluate_dataset(base_model, test_dataset, tokenizer)
    ft_results = evaluate_dataset(fine_tuned_model, test_dataset, tokenizer)

    return {
        "base_model": {
            "exact_match": base_results["exact_match_rate"],
            "avg_similarity": base_results["avg_similarity"],
        },
        "fine_tuned_model": {
            "exact_match": ft_results["exact_match_rate"],
            "avg_similarity": ft_results["avg_similarity"],
        },
        "improvement": {
            "exact_match_delta": ft_results["exact_match_rate"] - base_results["exact_match_rate"],
            "similarity_delta": ft_results["avg_similarity"] - base_results["avg_similarity"],
        }
    }
```

**Example output:**
```
Base model: exact_match=0.45, avg_similarity=0.72
Fine-tuned: exact_match=0.78, avg_similarity=0.89
Improvement: exact_match +33 points, similarity +0.17
```

---

## 4. Regression Testing

Fine-tuning can improve performance on the target task but degrade performance elsewhere. Test for regressions:

```python
def regression_test(fine_tuned_model, base_model, regression_dataset, tokenizer) -> dict:
    """
    Test that fine-tuning didn't break general capabilities.
    """
    regression_tasks = [
        {
            "name": "factual_qa",
            "dataset": load_dataset("truthful_qa", split="validation"),
        },
        {
            "name": "common_sense",
            "dataset": load_dataset("hellaswag", split="validation"),
        },
        {
            "name": "instruction_following",
            "dataset": load_dataset("ifEval", split="validation"),
        },
    ]

    results = {}
    for task in regression_tasks:
        base_score = evaluate_task(base_model, task["dataset"], task["name"])
        ft_score = evaluate_task(fine_tuned_model, task["dataset"], task["name"])

        regression = base_score - ft_score  # Positive = regression
        results[task["name"]] = {
            "base": base_score,
            "fine_tuned": ft_score,
            "regression": regression,
            "acceptable": regression < 0.05  # Allow 5% regression
        }

    return results
```

**Acceptable regression threshold:** Generally<5% regression on general capabilities. If the model regresses 10%+ on common sense reasoning, that's a problem.

---

## 5. Human Evaluation

Automated metrics don't capture everything. Human evaluation is the gold standard:

```python
def human_evaluate(results: list[dict], n_samples: int = 50) -> dict:
    """
    Have humans rate a sample of outputs.
    """
    # Sample random examples
    sample = random.sample(results, min(n_samples, len(results)))

    ratings = []
    for r in sample:
        rating = input(f"""
Input: {r['input'][:100]}...
Expected: {r['expected'][:100]}...
Generated: {r['generated'][:100]}...

Rate: 1=bad, 2=okay, 3=good, 4=excellent
> """)
        ratings.append(int(rating))

    return {
        "avg_rating": statistics.mean(ratings),
        "rating_distribution": {
            1: ratings.count(1),
            2: ratings.count(2),
            3: ratings.count(3),
            4: ratings.count(4),
        },
        "n_evaluated": len(ratings)
    }
```

**When to use human evaluation:**
- Quality is subjective (tone, style, clarity)
- Automated metrics don't correlate with user satisfaction
- Final validation before shipping

---

## 6. The Iteration Loop

Fine-tuning is iterative:

```
┌─────────────────────────────────────────────────────────────┐
│ ITERATION LOOP                                              │
│                                                             │
│  Train → Evaluate → Analyze failures → Improve data → Train │
│    ↑__________________________________________________|     │
└─────────────────────────────────────────────────────────────┘
```

**Common iteration paths:**

| Problem | Fix |
|---------|-----|
| Exact match too low | More training data, higher rank |
| Semantic similarity low | Improve data quality, check for inconsistencies |
| Overfitting | Reduce epochs, increase dropout, more data |
| Regression on general tasks | Reduce training epochs, check data distribution |
| Model not learning specific format | Add more examples of the format |
| Model outputting wrong style | Curate data to match desired style |

---

## 7. When to Ship

Ship criteria:

```
✅ READY TO SHIP WHEN:
─────────────────────────────────
• Test set exact_match > threshold (e.g., 80%)
• Test set avg_similarity > threshold (e.g., 0.85)
• No regression > 5% on general benchmarks
• Human evaluation average > 3.5/4.0
• A/B test shows improvement in production
```

**The A/B test is the final arbiter.** Even if offline metrics look good, test in production with real traffic before full rollout.

---

## Exercises

### Exercise 1: Interpret Results

Your evaluation shows:
- Base model: exact_match=0.45, avg_similarity=0.72
- Fine-tuned: exact_match=0.78, avg_similarity=0.89
- BUT: regression on common_sense: -12%

What does this mean? What do you do?

### Exercise 2: Threshold Setting

How do you decide what "good enough" is for exact_match and similarity thresholds?

### Exercise 3: Iteration Decision

After fine-tuning, your model scores 75% exact_match on the test set. A/B test shows 60% of users prefer the fine-tuned model over the base model.

Is this good enough to ship? What's missing?

---

## Next Step

Continue to [production-deployment.md](./production-deployment.md) — serving fine-tuned models, monitoring, and updating.
