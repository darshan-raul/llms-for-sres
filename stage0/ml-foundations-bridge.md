---
title: "0A — ML Foundations Bridge"
description: Supervised vs unsupervised vs RL, training vs inference, overfitting — the vocabulary of ML for engineers who never studied it formally
author: darshan
created: 2026-06-05
tags: [stage-0, ml, foundations, supervised, unsupervised, training, inference]
---

# 0A — ML Foundations Bridge

**Module:** stage0/ml-foundations-bridge.md  
**Goal:** Build the vocabulary of ML — what it means for a system to "learn," and how that connects to what you're already doing with infrastructure.  
**Prerequisites:** None. This is the start.

---

## 1. What Does "Learning" Actually Mean?

You've worked with systems that follow rules:

- **Wazuh** — rules match patterns in logs, fire alerts
- **SIEM** — correlation rules link events across sources
- **Load balancer** — health checks + round-robin (or least-connections, or weighted)
- **Ansible** — idempotent tasks that converge system state

In all these cases, **a human wrote the rules**. The system follows them. If the rules are wrong, the output is wrong.

ML is different: the system **derives rules from examples**. You don't tell it "alert when CPU > 90% for 5 minutes." You show it thousands of examples of "normal CPU behavior" and "high CPU behavior" and it figures out the boundary.

```
Traditional: Human writes rules  →  System follows rules  →  Output
ML:           Data + Algorithm   →  System learns rules   →  Output
```

This is the core mental shift. ML isn't magic — it's optimization. The "learning" is the system finding the rule parameters that minimize error on the examples it saw.

---

## 2. The Three Paradigms: Supervised, Unsupervised, Reinforcement

### 2A — Supervised Learning

You give the model: **input + correct output**. It learns to map the first to the second.

```
Example: Email spam classifier
  Input:  "Congratulations! You've won $1,000,000"
  Label:  "spam"

 Input:  "Can we reschedule tomorrow's standup?"
  Label:  "not spam"

Show the model 10,000 of these → it learns to distinguish spam from not-spam
```

**DevOps parallel:** This is like writing a Prometheus alerting rule after looking at historical data. You studied3 months of CPU graphs, noticed that "spikes above 95% for > 3 minutes" usually precedes incidents, and wrote a rule. You supervised the learning.

Supervised learning is the most common paradigm. Most production ML is supervised.

**Common supervised tasks:**
- Classification — which category? (spam/not spam, incident/okay)
- Regression — what number? (CPU usage next hour, expected latency)

### 2B — Unsupervised Learning

You give the model: **input only**. It finds structure without labels.

```
Example: Clustering log messages
  Input:  10,000 log lines from your prod cluster
  Output: Groups of similar logs (without being told what the groups mean)

  Group1: "connection refused" logs
  Group 2: "OOM killed" logs
  Group 3: "slow query" logs
```

**DevOps parallel:** This is like using `sort | uniq -c` on your logs to find the most common messages — but at scale, finding patterns across millions of lines without pre-defining what you're looking for.

**Common unsupervised tasks:**
- Clustering — group similar items (k-means, hierarchical)
- Dimensionality reduction — compress many features into fewer (PCA, t-SNE)
- Anomaly detection — find things that don't fit (isolation forest, autoencoders)

### 2C — Reinforcement Learning (RL)

The model learns by **acting in an environment and getting rewards or penalties**.

```
Example: Training a policy for autonomous incident response
  Agent observes: current system metrics
  Agent takes action: "restart service X" or "scale up Y"
  Environment responds: metrics improve or degrade
  Reward: incident resolved quickly with minimal user impact
  Penalty: alert storm, downtime, false escalations

Thousands of simulated incidents → agent learns a good incident response policy
```

**DevOps parallel:** This is like chaos engineering — you inject failures, observe system behavior, and learn what breaks what. RL automates that loop.

RL is how you train agents that make sequential decisions. RLHF (Reinforcement Learning from Human Feedback) — used in ChatGPT and Claude — is a variant where human preferences guide the reward signal.

---

## 3. Training vs Inference

These are the two phases of any ML system:

### Training
- The model learns from data
- Computationally expensive — can take hours to weeks on GPUs
- One-time (or periodic) cost
- Output: a **model file** (weights)

### Inference
- The trained model makes predictions on new data
- Computationally cheap (compared to training) — optimized for speed
- Ongoing cost, scales with usage
- This is what you pay for when you call an LLM API

```
Training:   Data + Algorithm →  Model Weights     (expensive, one-time)
Inference:  Model Weights + New Input →  Prediction (cheap, per-request)
```

**DevOps parallel:** Training is like compiling a binary. Inference is like running it. You compile once (train), then run many times (infer). The compiled artifact (model weights) is what gets deployed.

For LLMs specifically:
- Pre-training = training from scratch on enormous corpora (expensive, done by OpenAI/Anthropic/etc.)
- Fine-tuning = continued training on a domain-specific dataset (cheaper, done by you)

---

## 4. Features, Labels, and Overfitting

### Features and Labels

In supervised learning, every example has:

- **Features** — the input (what you measure)
- **Label** — the correct output (what you want to predict)

```
Example: Predicting whether a Kubernetes pod will crash in the next hour

Features (input):
  - current CPU usage:87%
  - memory usage: 1.2GB
  - restart count: 2
  - time since last restart: 45 minutes
  - pod age: 3 days

Label (output):
  - will_crash: True
```

The model learns to map features → label. Once trained, you give it features and it predicts the label.

### Overfitting

The model memorizes the training data instead of learning the general pattern.

```
Symptoms of overfitting:
  - Training accuracy: 99%
  - Validation accuracy: 60%  ← big gap = overfitting
  - Model works perfectly on last week's data
  - Model fails completely on this week's data
```

**DevOps parallel:** This is like writing an alert rule that only catches the exact incident you had last Tuesday. It worked for that one case, but it's not generalizable. You overfit your alert to one historical event.

**How to detect:** Split your data into training and validation sets. If the model performs far better on training than validation, it's overfitting.

**How to fix:**
- More training data
- Regularization (penalize complex models)
- Simpler model architecture
- Early stopping (stop training before it memorizes)

---

## 5. The ML Pipeline Mental Model

Every ML system follows the same pipeline:

```
Raw Data → Cleaning → Feature Engineering → Training → Evaluation → Deployment → Inference
     ↑ ↑              ↑ ↑          ↑           ↑
 source fix nulls     extract tune measure serve
 issues      normalize meaningful hyper- on held- predictions
                outliers     attributes    parameters out data in production
```

**DevOps parallel:** This is your CI/CD pipeline. Each stage has inputs, outputs, and failure modes. Data cleaning is like input validation. Feature engineering is like transformation steps. Deployment is like releasing to production.

The stage that surprises most people: **feature engineering** is usually80% of the work in real ML projects. Getting the right features — the right measurements of the system — matters more than the algorithm choice.

---

## 6. The DevOps Mental Bridge

Here's the key insight:

| Traditional System | ML Equivalent |
|-------------------|--------------|
| Hand-written rules (Wazuh, SIEM) | Learned rules (ML model) |
| Compile-time logic | Trained weights |
| Configuration as code | Training data as code |
| Unit tests for logic | Validation set for model quality |
| Deployment pipeline | Inference serving |
| Alert on rule match | Alert on model confidence drop |
| Config drift = failure | Data drift = model degradation |

ML systems are just software systems with a different kind of logic — learned logic instead of hand-written logic. The engineering practices transfer almost entirely.

---

## Exercises

### Exercise 1: Classify These

For each scenario, identify whether it's supervised, unsupervised, or reinforcement learning:

1. You have100,000 log lines. You run k-means clustering to find groups of similar messages.
2. You train a model to predict pod crash risk based on last30 days of Kubernetes metrics.
3. You build an agent that learns to automatically scale pods based on reward signals from latency SLOs.
4. You use PCA to reduce50 infrastructure metrics to 5 principal components for anomaly detection.
5. You fine-tune a model on your company's incident history so it understands your specific alert taxonomy.

Answers: 1=Unsupervised, 2=Supervised, 3=RL, 4=Unsupervised, 5=Supervised

### Exercise2: Training vs Inference

A colleague says: "We need to buy a GPU server so we can run the model in production."

What's wrong with this statement? What clarifying questions would you ask?

Hint: Training and inference have very different compute requirements. "Running the model" usually means inference.

### Exercise 3: Overfitting Diagnosis

You deploy a model that predicts incident severity. After deployment:

- Training data (last 6 months):94% accuracy
- Last week's production data: 61% accuracy

What's likely happening? What would you investigate first?

---

## Next Step

Continue to [gradient-descent.md](./gradient-descent.md) — what "learning" actually means mathematically, without the math.
