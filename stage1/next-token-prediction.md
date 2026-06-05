---
title: "1B — Next-Token Prediction"
description: How LLMs generate text — temperature, top-p, top-k, and the probabilistic nature of generation
author: darshan
created: 2026-06-05
tags: [stage-1, llm, generation, temperature, top-p, top-k, logits]
---

# 1B — Next-Token Prediction

**Module:** stage1/next-token-prediction.md  
**Goal:** Understand how LLMs generate text — the mechanics of next-token prediction, and what controls output variability.  
**Prerequisites:** stage1/transformer-architecture.md

---

## 1. LLMs Are Next-Token Predictors

A language model is, at its core, a function that predicts the next token given all previous tokens:

```
P(next_token | previous_tokens)
```

That's it. The entire "intelligence" of an LLM is just a very good function for predicting what token comes next.

```
Input: "The Kubernetes"
Model predicts: "cluster" (highest probability)
Input: "The Kubernetes cluster is"
Model predicts: "running" (highest probability)
Input: "The Kubernetes cluster is running"
Model predicts: "on" (highest probability)
```

The model generates text **one token at a time**. Each token is conditioned on everything before it. This is called **autoregressive generation**.

---

## 2. The Generation Process Step by Step

Here's exactly what happens when you call an LLM:

```
Step 1: Tokenize the input
  "Explain poddisruptionbudget" → [23441, 18947, 5432, 987]

Step 2: Embed each token to a vector
  [embedding(23441), embedding(18947), embedding(5432), embedding(987)]

Step 3: Pass through all transformer layers (forward pass)
  Each layer applies self-attention + FFN
  Output: a probability distribution over ALL possible next tokens

Step 4: Sample ONE token from the probability distribution
  (This is where temperature/top-p/top-k come in)

Step 5: Append the token to the input, repeat until done
```

The output of the final layer is a **logits vector** — one raw score per token in the vocabulary. Softmax converts these to probabilities.

```
Vocabulary size: ~50,000-100,000 tokens
Final layer output: [logit_0, logit_1, ..., logit_99999]
Softmax: [p_0, p_1, ..., p_99999] where Σp_i = 1
Sample one token from this distribution → next token
```

---

## 3. Softmax: Converting Scores to Probabilities

The **softmax function** turns raw logits into probabilities:

```
p_i = exp(logit_i) / Σ exp(logit_j)
```

Higher logit → higher probability. The exponential makes differences more pronounced — a token with a much higher logit gets a much higher probability.

```python
import math

def softmax(logits):
    exp_scores = [math.exp(l) for l in logits]
    total = sum(exp_scores)
    return [s / total for s in exp_scores]

# Example: vocabulary of 3 tokens, logits = [2.0, 1.0, 0.5]
logits = [2.0, 1.0, 0.5]
probs = softmax(logits)
# [0.659, 0.242, 0.099] — token 0 is most likely at 65.9%
```

The token with the highest probability is called the **greedy** choice. But greedy doesn't always produce the best text — sometimes a less likely token early on leads to better overall output.

---

## 4. Temperature: Controlling Randomness

**Temperature** controls how random the next-token selection is. It's applied to the logits before softmax:

```
p_i = exp(logit_i / T) / Σ exp(logit_j / T)
```

| Temperature | Effect | Use Case |
|------------|--------|---------|
| **T = 0** | Greedy — always pick highest probability token | Deterministic, reproducible outputs |
| **T = 0.7** | Low randomness — mostly high-prob tokens, occasional variation | Focused, coherent generation |
| **T = 1.0** | No adjustment — uses raw model probabilities | Baseline |
| **T = 1.5-2.0** | High randomness — picks lower-prob tokens more often | Creative, brainstorming |

```python
def sample_with_temperature(logits, temperature):
    if temperature == 0:
        return argmax(logits)  # greedy

    # Scale logits by 1/temperature, then softmax
    scaled = [l / temperature for l in logits]
    probs = softmax(scaled)

    # Sample from distribution
    import random
    return random.choices(range(len(probs)), weights=probs, k=1)[0]
```

**DevOps parallel:** Temperature is like log verbosity. T=0 is ERROR level (only the most important). T=2.0 is DEBUG level (everything is interesting, even unlikely stuff).

---

## 5. Top-P (Nucleus Sampling)

**Top-p** (nucleus) sampling picks from the smallest set of tokens whose cumulative probability exceeds p.

Instead of choosing from all tokens (which can include very unlikely ones), top-p builds a truncated distribution:

```
Sort tokens by probability (descending):
  Token A: 0.52  (cumulative: 0.52)
  Token B: 0.18  (cumulative: 0.70)  ← stop here, p=0.7
  Token C: 0.15  (cumulative: 0.85)  ← excluded
  Token D: 0.08  (cumulative: 0.93)
  ...

Top-p = 0.7 → sample from [A, B] only
```

Top-p=1.0 → all tokens (equivalent to no truncation)
Top-p=0.9 → sample from tokens that make up 90% of probability mass

**Top-p is generally preferred over temperature** — it adapts to the shape of the distribution. When the model is confident (one clear answer), it samples from fewer tokens. When uncertain, it considers more.

---

## 6. Top-K Sampling

**Top-k** sampling is simpler: always pick from the k highest-probability tokens.

```
Top-k = 3 → always sample from the 3 most likely tokens
```

The problem with top-k: if the top-3 tokens have probability [0.95, 0.03, 0.01] and you set k=3, you might pick token B (3%) when token A is clearly right. Top-p avoids this by setting the threshold dynamically.

In practice:
- **Top-p = 0.9** is a good default for most applications
- **Temperature = 0.7** for focused tasks, **1.0+** for creative tasks
- **Top-k** is sometimes used alongside top-p for additional control

---

## 7. Stopping the Generation

Generation continues until:
- The model outputs a **stop token** (special end-of-sequence token)
- A maximum token limit is reached (to prevent infinite loops)
- A stop sequence is generated (e.g., the model generates "###" as a signal to stop)

```python
# Typical generation loop
max_new_tokens = 500
stop_token_id = 151643  # </s> in Llama's vocabulary

generated = input_token_ids
for _ in range(max_new_tokens):
    logits = model.forward(generated)          # get next logits
    next_token = sample(logits, temperature)  # sample one token
    generated.append(next_token)
    if next_token == stop_token_id:
        break
```

---

## 8. The DevOps Mental Bridge

| Generation Component | DevOps Equivalent |
|--------------------|------------------|
| Logits | Raw scores before normalization (like unsampled metrics) |
| Softmax | Score normalization (like rate conversion) |
| Temperature | Entropy control — higher = more chaotic output |
| Top-p | Dynamic thresholding — adaptive cutoff |
| Top-k | Fixed thresholding — always consider k options |
| Greedy (T=0) | Always pick the primary / failback path |
| Autoregressive loop | Sequential processing pipeline — each step depends on previous |
| Max tokens | Request timeout — prevent runaway generation |

---

## Exercises

### Exercise 1: Temperature Intuition

For each scenario, what temperature would you use?

1. A code generation tool where reproducibility matters.
2. A brainstorming assistant that generates creative product names.
3. A factual Q&A system where you want consistent answers.
4. A roleplay character that should feel unpredictable.

### Exercise 2: Top-P vs Top-K

A colleague sets `top_p=0.5`. What does this mean operationally?

### Exercise 3: Greedy vs Sampling

Why does greedy decoding (temperature=0) sometimes produce worse text than sampling?

Hint: Consider the sentence "The best feature of Kubernetes is its ___"

---

## Next Step

Continue to [context-window.md](./context-window.md) — why context has limits, KV cache, and positional encoding.
