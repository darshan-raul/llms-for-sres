---
title: "1E — Quantization"
description: INT8, INT4, GGUF, GPTQ — reducing model weight precision to run large models on smaller hardware
author: darshan
created: 2026-06-05
tags: [stage-1, llm, quantization, gguf, gptq, int8, int4, local-inference]
---

# 1E — Quantization

**Module:** stage1/quantization.md  
**Goal:** Understand quantization — what it is, why it matters for local inference, and how to choose between methods.  
**Prerequisites:** stage1/transformer-architecture.md

---

## 1. Why Quantization Exists

A large language model like Llama 3.1 70B is stored as **float32** (32-bit floating point) weights by default:

```
float32 = 4 bytes per parameter
70 billion parameters × 4 bytes = 280 GB
```

You need 280 GB of GPU memory just to hold the weights — before even considering the KV cache, activations, or operating overhead.

**Most GPUs:** 8-24 GB (consumer), 80 GB (H100). 280 GB requires 4+ H100s.

**Quantization** reduces the precision of the weights, dramatically reducing memory requirements:

```
float32 (32-bit):  4 bytes/param  →  280 GB for 70B
int8   (8-bit):    1 byte/param   →  70 GB  for 70B   (4x smaller)
int4   (4-bit):    0.5 byte/param →  35 GB  for 70B   (8x smaller)
```

The same 70B model at INT4 runs on a single A100 (80 GB) instead of requiring 4+ H100s.

---

## 2. What Quantization Actually Does

Quantization converts high-precision weights to lower-precision representations.

### Static Quantization (Post-Training)

```python
# Simple example of symmetric quantization

# Original: float32 weights
weights_f32 = [0.123, -0.456, 1.789, ...]

# Find the max absolute value (scale)
scale = max(abs(w) for w in weights_f32)  # 1.789

# Quantize to int8: map [-scale, scale] → [-127, 127]
weights_i8 = [round(w / scale * 127) for w in weights_f32]
# [9, -36, 127, ...]

# Dequantize when used: multiply by scale
weights_recovered = [w_i8 / 127 * scale for w_i8 in weights_i8]
# [~0.123, ~-0.456, ~1.789, ...]  (some precision loss)
```

### The Key Idea: Scale Factors

Each weight tensor gets its own **scale factor** (and often a zero-point for asymmetric quantization). The dequantization is approximate — not all values map back perfectly.

**Quantization error = the difference between original and dequantized values.**
More compression = more error = potentially worse model quality.

---

## 3. INT8 vs INT4: The Tradeoff

| Format | Memory Reduction | Quality Impact | Speed |
|--------|----------------|---------------|-------|
| FP16 (baseline) | 1x | None | Baseline |
| INT8 | 2x smaller | Minimal (<1% quality loss) | 1.5-2x faster |
| INT4 | 4x smaller | Moderate (2-10% depending on model) | 2-4x faster |
| INT2 | 8x smaller | Significant (usually too degraded) | Limited support |

**INT8 is the safe default** — the quality loss is usually imperceptible for most tasks. INT4 is popular for running very large models on limited hardware, but you should evaluate quality.

---

## 4. Quantization Methods: GGUF vs GPTQ vs AWQ

### GGUF (GPT-Generated Unified Format)

Used by **llama.cpp** and **Ollama**. Models are quantized and saved in GGUF format.

```bash
# Download a GGUF-quantized model
# The file itself is quantized — no extra work needed
# Examples: llama-3.1-70B-instruct-Q4_K_M.gguf
```

**GGUF pros:**
- Easiest to use — just download and run
- Good for CPU + GPU mixed inference (llama.cpp handles this well)
- Wide tooling support

**GGUF cons:**
- Quality can be slightly worse than GPTQ at same size
- Not optimized for pure GPU serving

**Naming convention:** `Q4_K_M` means:
- Q4 = 4-bit quantization
- K_M = medium K (specific quantization strategy)

### GPTQ (Generative Pre-trained Transformer Quantization)

Used for **auto-llm**, **text-generation-inference**, **vLLM**. GPU-optimized.

```python
# Example using the GPTQ library
from auto_gptq import AutoGPTQQuantizer, BaseQuantizeConfig

quantize_config = BaseQuantizeConfig(bits=4, desc_act=True)
model.quantize(training_dataset, quantize_config=quantize_config)
model.save_quantized("llama-70b-gptq-4bit")
```

**GPTQ pros:**
- Better quality per bit than naive quantization
- Optimized for GPU inference
- Used in Hugging Face model Hub

**GPTQ cons:**
- Requires GPU with enough VRAM to load the full model first (for calibration)
- More complex workflow

### AWQ (Activation-Aware Weight Quantization)

Newer method that considers activation distributions during quantization — typically **higher quality than GPTQ at the same bit width**.

```python
from awq import AutoAWQ

quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4}
model.quantize(tokenizer, quant_config)
```

**AWQ pros:**
- Better quality than GPTQ at same size
- Better for tasks with outlier activations

**AWQ cons:**
- Newer, less tooling support

---

## 5. KV Cache Quantization

It's not just model weights that get quantized. The **KV cache** can also be quantized to reduce memory during inference.

```
Without KV cache quantization:
  128K context × 80GB KV cache = most of your GPU memory

With KV cache INT8:
  128K context × 40GB KV cache = more room for model weights
```

vLLM supports **FP8 KV cache** (good accuracy/speed tradeoff). This is a production optimization, not a model format choice.

---

## 6. Choosing a Quantization Format

Use this decision guide:

```
┌─────────────────────────────────────────────────────────┐
│ Running locally on your laptop (no dedicated GPU)?      │
│ Yes → GGUF Q4_K_M (llama.cpp / Ollama)                 │
│ No ↓                                                   │
│ Running on a GPU server (vLLM / TGI)?                  │
│ Yes → GPTQ or AWQ Q4_K_M                              │
│ No ↓                                                   │
│ Memory is very tight?                                  │
│ Yes → GGUF Q3_K_M or Q2_K (more compression, less quality)│
│ No → GGUF Q4_K_M (safe default)                        │
└─────────────────────────────────────────────────────────┘
```

**Practical defaults:**
- **Llama 3.1 8B:** Q4_K_M fits in 6 GB — runs on any GPU, even CPU with llama.cpp
- **Llama 3.1 70B:** Q4_K_M fits in 40 GB — needs 1x A100 (80 GB) or 1x H100
- **Llama 3.1 405B:** Q4_K_M fits in ~230 GB — needs multiple H100s

---

## 7. When Quantization Matters for Your Work

| Scenario | Quantization Relevance |
|----------|----------------------|
| Using API (OpenAI, Anthropic) | None — provider handles this |
| Running Llama on a 24GB GPU | Critical — must quantize to fit |
| Local development / testing | GGUF is easiest |
| Production self-hosted | GPTQ/AWQ for GPU servers |
| CPU-only inference | GGUF is your only real option |

For production RAG and agentic applications (Stages 3-4), quantization is essential knowledge if you're running models locally. API-based work largely abstracts this away.

---

## Exercises

### Exercise 1: Memory Calculation

You have a 70B parameter model. Calculate the GPU memory needed at:
- float32
- float16
- int8
- int4

### Exercise 2: Which Format?

For each scenario, which quantization format would you choose?

1. You have a MacBook M3 Pro (36GB unified memory) and want to run Llama 3 8B.
2. You have an A100 80GB and want to serve Llama 3.1 70B with low latency.
3. You have an RTX 4090 24GB and want to experiment with Mistral 7B.

### Exercise 3: Quality Tradeoff

A colleague says: "Q4 is always worse than Q8, so we should never use Q4."

What's the counter-argument? When might Q4 be the better choice?

---

## Next Step

Continue to [inference-cost-models.md](./inference-cost-models.md) — tokens/second, memory bandwidth, and the economics of serving.
