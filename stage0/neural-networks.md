---
title: "0C — Neural Networks"
description: Layers, weights, activations, loss functions — the anatomy of a neural network explained for infrastructure engineers
author: darshan
created: 2026-06-05
tags: [stage-0, ml, neural-networks, layers, activations, weights]
---

# 0C — Neural Networks

**Module:** stage0/neural-networks.md  
**Goal:** Understand the anatomy of a neural network — layers, weights, activations, loss functions.  
**Prerequisites:** stage0/gradient-descent.md

---

## 1. What Is a Neural Network?

A neural network is a function made of layers. It takes an input, passes it through layers of computation, and produces an output.

The name comes from the fact that it was originally inspired by biological neurons — but the analogy is loose at best. Think of it more as a **pipeline of matrix multiplications** with non-linear "squashing" functions in between.

```
Input → Layer1 → Layer 2 → Layer 3 → ... → Layer N → Output
 ↑ ↑           ↑
       weights    weights    weights
```

Each layer:
1. Takes input from the previous layer
2. Applies a **weighted sum** (each input × a weight, summed)
3. Passes the result through an **activation function** (squashes it)
4. Passes the squashed result to the next layer

The "learning" is finding the right weights. Gradient descent (Stage 0B) does that automatically.

---

## 2. Anatomy of a Single Neuron

A single neuron (also called a **perceptron**) does three things:

```
Input Weights      Weighted Sum      Activation      Output
 [x1] ──► [w1] ──────────────────────►
                                   ┌──► σ() ──► y
 [x2] ──► [w2] ──► Σ(wi·xi) + b ──┘
                                   └──► (dropped if below threshold)
 [x3] ──► [w3] ──────────────────────►
```

1. **Multiply** each input by its weight (x₁ × w₁, x₂ × w₂, etc.)
2. **Sum** all the weighted inputs, plus a **bias** (b)
3. **Pass through activation** — a function that squashes the output

The activation function is what makes the network non-linear. Without it, stacking layers would be equivalent to a single linear transform (boring). With it, the network can learn complex patterns.

---

## 3. Common Activation Functions

An activation function "squashes" the output of a neuron to keep values in a useful range.

| Activation | Formula | Use Case | Shape |
|------------|---------|----------|-------|
| **ReLU** | max(0, x) | Hidden layers (most common) | Clamps negatives to 0 |
| **Sigmoid** | 1/(1+e⁻ˣ) | Binary classification output | S-curve, 0 to 1 |
| **Tanh** | (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ) | Hidden layers | S-curve, -1 to 1 |
| **Softmax** | eˣⱼ/Σeˣᵢ | Multi-class output | Turns logits into probabilities |

**ReLU** is the workhorse of modern networks. It's simple, fast, and works well in most cases. "ReLU is all you need" is a running joke because it keeps being true.

**Softmax** is used for classification over multiple classes — it turns a vector of raw scores into probabilities that sum to 1.

---

## 4. Layers: Input, Hidden, Output

A neural network has three types of layers:

### Input Layer
- Receives your raw data (features)
- No computation — just passes data forward
- Size = number of features in your data

### Hidden Layers
- Do the computation
- "Hidden" because you don't see their outputs directly
- Deep networks have many hidden layers (hence "deep learning")
- Each hidden layer learns increasingly abstract features

### Output Layer
- Produces the final prediction
- Size depends on the task:
  - Binary classification: 1 neuron (sigmoid)
  - Multi-class classification: N neurons (softmax)
  - Regression: 1 neuron (linear/no activation)

```
Input (4 features) → Hidden1 (64 neurons) → Hidden2 (32 neurons) → Output (1 neuron)
```

---

## 5. Weights and Biases

**Weights** and **biases** are the parameters the model learns.

- **Weight (w):** how much does this input matter? Positive = excites, negative = inhibits
- **Bias (b):** baseline output even when all inputs are zero

For a layer with 4 inputs and 64 outputs, you have:
- 4 × 64 = 256 weights
- 64 biases
- Total: 320 parameters

For a large language model like GPT-4, you're talking about hundreds of billions of parameters. This is why these models need GPUs to train and serve.

**DevOps parallel:** Weights are like alert rule thresholds. Bias is like a baseline offset. Gradient descent tunes these automatically, the way you'd tune alert thresholds based on historical data — but at massive scale.

---

## 6. Forward Pass vs Backward Pass

Training a neural network has two phases:

### Forward Pass
```
Input → [weighted sum + bias] → [activation] → [weighted sum + bias] → ... → Output
```
You pass data through the network to get a prediction. This is just computation — no learning yet.

### Backward Pass (Backpropagation)
```
Output loss → gradient of each weight → update each weight (step downhill)
```
You measure how wrong the prediction was (loss), then compute how much each weight contributed to that error. You adjust each weight in the direction that reduces the error.

One forward pass + one backward pass = one training step. Repeat for millions of steps = a trained model.

---

## 7. Loss Functions: How We Measure Error

The output layer uses a **loss function** to measure how wrong the prediction was. The backward pass then minimizes this loss.

| Task | Loss Function | Output |
|------|--------------|--------|
| Binary classification | Binary Cross-Entropy | Probability of class 1 |
| Multi-class classification | Cross-Entropy | Probability distribution over classes |
| Regression | Mean Squared Error (MSE) | Raw number |

**DevOps parallel:** This is like your incident severity scoring. Binary classification is "will this pod crash or not?" (yes/no). Multi-class is "is this a network issue, memory issue, or CPU issue?" Regression is "what will the latency be in 5 minutes?"

---

## 8. The Network as a Feature Hierarchy

One of the remarkable things about deep neural networks: each layer learns features that are more abstract than the previous.

```
Image input:
Layer 1: learns edges and curves
Layer 2: learns shapes and textures
Layer 3: learns object parts (wheels, faces)
Layer 4: learns full objects (cars, people)
Output: classification
```

This is called the **feature hierarchy**. Early layers learn low-level patterns. Later layers learn high-level concepts built from low-level ones.

For LLMs, the same applies to text:
```
Token embeddings → positional patterns → syntactic structures → semantic meaning → reasoning
```

---

## Exercises

### Exercise 1: Network Shape

You have:
- Input: 512 features (e.g., a 512-dimensional embedding)
- Hidden layer 1: 256 neurons
- Hidden layer 2: 128 neurons
- Output: 1 neuron (binary classification)

How many parameters (weights + biases) in each layer?

Hint: Layer with input size I and output size O has I×O weights + O biases.

### Exercise 2: Activation Functions

For each task, which activation should the output layer use?

1. Predict whether a log line is an error or normal.
2. Predict which of5 incident types this log belongs to.
3. Predict the CPU usage of a pod in 5 minutes.

Answers: 1=Sigmoid (binary), 2=Softmax (multi-class), 3=Linear/None (regression)

### Exercise 3: Forward vs Backward

A colleague says: "I ran the model once and got 60% accuracy. I ran it again and got 61%."

Is this forward pass or backward pass? How do you know?

---

## Next Step

Continue to [tokenization.md](./tokenization.md) — how text gets broken into pieces for LLMs.
