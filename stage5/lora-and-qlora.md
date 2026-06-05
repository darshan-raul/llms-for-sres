---
title: "5B — LoRA and QLoRA"
description: The mental model behind parameter-efficient fine-tuning — rank, alpha, target modules, and why it works
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, lora, qlora, parameter-efficient, low-rank-adaptation]
---

#5B — LoRA and QLoRA

**Module:** stage5/lora-and-qlora.md  
**Goal:** Understand how LoRA works at an intuitive level — without the math. Know when to use it and how to tune rank/alpha.  
**Prerequisites:** stage5/when-to-finetune.md, stage1/transformer-architecture.md

---

## 1. The Fine-tuning Problem

A7B parameter model has 7 billion numbers (weights) that define how it behaves. Full fine-tuning updates all 7 billion weights:

```
Full Fine-tuning:
────────────────
7B parameters to update
↓
Requires:7B × 4 bytes = 28GB of VRAM minimum (for fp32 training)
          Plus gradients, optimizer states, activations...
          → Needs 80GB+ VRAM (A100/H100)

That's expensive hardware. And it's slow.
```

**LoRA's insight:** Instead of updating all 7B weights, can we update something much smaller and get similar results?

---

## 2. The Low-Rank Insight

Here's the key observation from the LoRA paper:

> "The weight updates in a pre-trained language model have a low 'intrinsic rank'."

Translation: When you fine-tune a model, the changes to the weights aren't spread randomly across all 7B parameters. The important changes cluster into a smaller subspace.

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Imagine all7B weights as a giant matrix │
│                                                             │
│  Full fine-tuning: updates every single value │
│  LoRA: identifies that only a small "subspace" of changes │
│        actually matters, and only updates that │
│                                                             │
│  Think of it like: │
│  • You want to repaint a house │
│  • Full fine-tuning = repaint every wall, ceiling, trim     │
│  • LoRA = repaint only the walls that guests see │
│    (the important parts) │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. How LoRA Works

LoRA adds small trainable matrices alongside the original frozen weights:

```
┌─────────────────────────────────────────────────────────────┐
│                   LoRA ARCHITECTURE                        │
│                                                             │
│  Original weight matrix W (frozen, 7B params):             │
│  W: [d_model × d_model] — NOT updated │
│                                                             │
│  LoRA adds two small matrices: │
│  A: [d_rank × d_model] — TRAINABLE (small)                │
│  B: [d_model × d_rank] — TRAINABLE (small)                 │
│                                                             │
│  Forward pass:                                             │
│  output = W × input + (B × A) × input                      │
│                                                             │
│  What gets trained: only A and B                            │
│  What stays frozen: W │
└─────────────────────────────────────────────────────────────┘
```

**The math:** `B × A` produces a matrix the same size as `W`, but it's computed as the product of two much smaller matrices. Only A and B are trained — W stays frozen.

**The rank (r):** The size of the small matrices. `r=8` means A is8×d_model and B is d_model×8. The smaller the rank, the fewer parameters trained.

---

## 4. The Rank and Alpha

Two key hyperparameters:

```python
# LoRA configuration
lora_config = {
    "r": 8,              # rank — how many dimensions of change to learn
    "lora_alpha": 16,    # scaling factor — amplifies the LoRA contribution
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],  # which layers to apply LoRA
}
```

**Rank (r):** How many dimensions of change to learn.

| Rank | Parameters Trained (approx) | Quality | Speed |
|------|----------------------------|---------|-------|
| r=2 | Very few | May underfit | Fastest |
| r=8 | Few | Good for simple tasks | Fast |
| r=16 | Moderate | Good for most tasks | Moderate |
| r=64 | Significant | Best quality | Slower |
| r=128 | Almost full fine-tune | Closest to full fine-tune | Slow |

**Alpha (lora_alpha):** A scaling factor. The LoRA contribution is scaled by `alpha/r`.

```python
# The effective learning rate for LoRA weights is alpha/r
# r=8, alpha=16 → effective LR is2x
# r=8, alpha=8  → effective LR is 1x (same as alpha)

# Rule of thumb: set alpha = 2×rank (or alpha = rank, then double if needed)
```

**The intuition:** Higher rank = more capacity to learn complex changes. Higher alpha = LoRA changes have more influence. But too high alpha can destabilize training.

---

## 5. Target Modules: Which Layers to Apply LoRA To

You don't apply LoRA to every layer. You target specific weight matrices:

```python
# Common target modules for transformer models
target_modules = [
    # Attention layers (where most of the "reasoning" happens)
    "q_proj",  # Query projection in attention
    "k_proj",  # Key projection in attention
    "v_proj",  # Value projection in attention
    "o_proj",  # Output projection in attention

    # Feedforward layers
    "gate_proj",  # Up gate in FFN
    "up_proj",    # Up projection in FFN
    "down_proj",  # Down projection in FFN
]
```

**What each does:**
- `q_proj`, `k_proj`, `v_proj`: How the model attends to input (attention patterns)
- `o_proj`: How attended information is transformed
- FFN layers: The "reasoning" between attention layers

**Common configurations:**

```python
# Minimal: only attention query/value projections
target_modules = ["q_proj", "v_proj"]

# Standard: all attention projections
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Full: attention + feedforward (more parameters, higher quality)
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
```

---

## 6. QLoRA: LoRA on Quantized Models

QLoRA = Quantized LoRA. The key insight: you can quantize the frozen base model to INT4 or INT8, and still train LoRA adapters on top.

```
┌─────────────────────────────────────────────────────────────┐
│                        QLoRA                                │
│                                                             │
│  Base model: Quantized to INT4 (4 bits per weight)          │
│  →7B model fits in ~3.5GB instead of ~14GB                │
│  → Can fit on a single24GB GPU │
│                                                             │
│  LoRA adapters: Still trained in fp16 or bf16              │
│  → Only the adapters need full precision                   │
│                                                             │
│  At inference: Apply LoRA adapters to the quantized base    │
│  → Minimal quality loss for most tasks                    │
└─────────────────────────────────────────────────────────────┘
```

**Why this matters:** QLoRA made fine-tuning accessible to anyone with a consumer GPU. A 7B model + QLoRA trains on a single RTX 3090/4090 (24GB). The same model with full fp16 fine-tuning needs an A100 (80GB).

---

## 7. LoRA Adapter Management

You can train multiple LoRA adapters for different tasks and swap them at inference:

```python
# Train adapters for different tasks
train_adapter(task="kubernetes-sre", base_model="meta-llama/Llama-3-8B", dataset=sre_data)
train_adapter(task="incident-response", base_model="meta-llama/Llama-3-8B", dataset=incident_data)
train_adapter(task="cost-analysis", base_model="meta-llama/Llama-3-8B", dataset=cost_data)

# At inference, swap adapters
def load_with_adapter(base_model: str, adapter: str):
    model = AutoPeftModel.from_pretrained(
        base_model,
        adapter,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return model

# Use the right adapter for the task
model = load_with_adapter("meta-llama/Llama-3-8B", "kubernetes-sre")
```

**The benefit:** One base model, many adapters. Switch between them at inference time without retraining. Like having different "modes" for the same model.

---

## 8. LoRA Hyperparameters: Practical Guide

| Hyperparameter | Range | Default | When to Increase | When to Decrease |
|---------------|-------|---------|-----------------|-----------------|
| rank (r) | 2-128 | 8 | Complex task, more data | Simple task, less data |
| lora_alpha | 2×r to 4×r | 2×r | Need more influence from LoRA | Training unstable |
| lora_dropout | 0.0-0.2 | 0.05 | Overfitting | Underfitting |
| target_modules | varies | q,v | — | — |

**Training stability signs:**
- Loss spiking → reduce learning rate or alpha
- No improvement → increase rank or epochs
- Overfitting → increase dropout, reduce epochs

---

## Exercises

### Exercise 1: Parameter Count

A 7B model with LoRA applied to q_proj and v_proj. Each projection is [4096 × 4096]. Rank r=8.

How many parameters are trained?

### Exercise 2: Alpha Adjustment

You set r=8, alpha=8. The effective scaling is alpha/r = 1. Training is unstable. What do you change?

### Exercise 3: Target Module Selection

A colleague applies LoRA to all 32 layers of a7B model, targeting q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, and down_proj. The training is slow and the model overfits.

What would you suggest?

---

## Next Step

Continue to [dataset-preparation.md](./dataset-preparation.md) — curation, formatting, quality filtering, and building training sets.
