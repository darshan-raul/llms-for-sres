---
title: "0B — Gradient Descent"
description: What "learning" actually means — the mental model without the math
author: darshan
created: 2026-06-05
tags: [stage-0, ml, gradient-descent, optimization, learning]
---

# 0B — Gradient Descent

**Module:** stage0/gradient-descent.md  
**Goal:** Understand what "learning" actually means mathematically — without doing the math.  
**Prerequisites:** stage0/ml-foundations-bridge.md

---

## 1. The Core Intuition

Gradient descent is the algorithm underneath almost all ML learning. Here's the intuition:

**You want to find the minimum of a function.** The function represents "how wrong the model is" — lower = better.

Think of it like being dropped in a foggy mountain landscape at night. You can't see the whole terrain. Your goal: find the lowest point.

The algorithm: **look around, step downhill, repeat.**

```
        Start
          ↓
        ↙   ↘
      ↙         ↘
    ↙             ↘
  ↙ ↘
(Low point found)
```

That's gradient descent. The "gradient" is the slope. "Descent" means going downhill.

The catch: you might find a **local minimum** — a low point that's not the lowest point in the entire mountain range. This is why training ML models is hard.

---

## 2. The Learning Rate: Step Size

The most important hyperparameter in gradient descent is the **learning rate** — how big a step you take each time.

| Learning Rate | What Happens |
|-------------|-------------|
| Too small | You move so slowly it takes forever to converge |
| Too large | You overshoot the minimum, bounce around, diverge |
| Just right | You converge to a good minimum in reasonable time |

**DevOps parallel:** This is like alert sensitivity:
- Too small: threshold so narrow you never fire (under-responsive)
- Too large: threshold so wide you get alert fatigue (over-responsive)
- Just right: catches real incidents without noise

Finding the right learning rate is usually the first tuning task when training a model.

---

## 3. Loss Functions: What We're Minimizing

The "function" we're minimizing is called the **loss function** (or cost function). It measures how wrong the model's predictions are.

| Task | Loss Function | What It Measures |
|------|--------------|-----------------|
| Regression (predict a number) | Mean Squared Error (MSE) | Average squared difference between prediction and actual |
| Classification (spam/not spam) | Cross-Entropy | How surprised the model is by its own predictions |
| Language modeling (next token) | Cross-Entropy | How surprised the model is by the actual next token |

Lower loss = model is less surprised by the correct answers = better predictions.

**DevOps parallel:** This is like measuring error rate in your alerting system. You tune alert thresholds to minimize false positives and false negatives. The alert rules are the "weights" in your system.

---

## 4. Batch, Mini-Batch, and Stochastic

When you train a model, you don't feed all your data through at once. Three options:

| Method | Data Per Step | Speed | Noise |
|--------|--------------|-------|-------|
| Batch GD | All training data | Slowest | Lowest |
| Stochastic GD (SGD) | One example | Fastest | Highest |
| Mini-Batch GD | Small batch (e.g., 32-64) | Balanced | Balanced |

Modern training almost always uses **mini-batch**. The batch size is another hyperparameter.

**DevOps parallel:**
- Batch: analyze every alert from the past year before writing any rules
- Stochastic: write a rule after each individual incident
- Mini-batch: batch-process a week's worth of incidents to write one improved rule

---

## 5. Epochs: How Many Passes

An **epoch** = one full pass through all training data.

```
Epoch 1: model sees all 10,000 training examples once
Epoch 2: model sees all 10,000 training examples again
...
Epoch 100: model has seen all 10,000 examples 100 times
```

More epochs = more training = model gets better (up to a point, then overfits).

**DevOps parallel:** This is like incident retrospectives. One retrospective makes you slightly better. Doing them for every incident for a year makes you much better — but eventually you hit diminishing returns, and if you over-interpret one bad incident, you start overfitting your processes.

---

## 6. The Learning Curve: Early Stopping

You watch the **learning curve** — loss on training and validation sets over epochs.

```
Loss
  │
  │  ╲
  │ ╲  ← training loss (keeps decreasing)
  │      ╲
  │       ╲_______________
  │ ╲
  │                      ╲ ← validation loss (starts increasing = overfitting)
  │
  └──────────────────────────→ Epochs
```

When **validation loss stops decreasing and starts increasing**, you're overfitting. **Early stopping** means you stop training at the minimum validation loss.

---

## 7. The Analogy in One Table

| Gradient Descent | DevOps Equivalent |
|-----------------|------------------|
| Loss function | Error rate / SLO violation rate |
| Minimizing loss | Reducing incidents / improving reliability |
| Learning rate | Alert sensitivity / automation aggressiveness |
| Epoch | Incident retrospective cycle |
| Batch size | How many incidents you batch before acting |
| Early stopping | Stop tuning when validation metrics degrade |
| Local minimum | A local fix that makes global reliability worse |
| Global minimum | The best overall configuration |

---

## Exercises

### Exercise 1: Learning Rate Intuition

A colleague says: "I set the learning rate to 0.0001 and let it train overnight. It should be done by morning."

What's the problem? What would you suggest instead?

### Exercise 2: Overfitting via Early Stopping

You monitor training and see this:

```
Epoch 10: train_loss=0.45, val_loss=0.38
Epoch 20: train_loss=0.22, val_loss=0.31
Epoch 30: train_loss=0.11, val_loss=0.34
Epoch 40: train_loss=0.06, val_loss=0.41
```

When should you have stopped training? Why?

### Exercise 3: Batch Size Analogy

For each scenario, identify whether it's batch, mini-batch, or stochastic:

1. You analyze every alert from the past year to write a new correlation rule.
2. You see an alert fire, immediately write a suppression rule for it.
3. You analyze a sample of 50 incidents from this week to tune alert thresholds.

Answers: 1=Batch, 2=Stochastic, 3=Mini-batch

---

## Next Step

Continue to [neural-networks.md](./neural-networks.md) — the anatomy of a neural network, layer by layer.
