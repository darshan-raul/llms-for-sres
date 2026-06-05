---
title: "7B — Quantization for Production"
description: Model quantization techniques — INT8, INT4, AWQ, GPTQ, GGUF — and when to use each
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, quantization, awq, gptq, gguf, int8, int4, model-size]
---

# 7B — Quantization for Production

**Module:** stage7/quantization-for-production.md  
**Goal:** Understand and apply quantization to make large models smaller, faster, and cheaper to serve.  
**Prerequisites:** stage7/vllm-tgi-serving-architectures.md

---

## 1. Why Quantization Matters

A70B model in FP16 needs ~140GB of GPU memory — far more than any single GPU.

Quantization reduces weight precision to fit more models in memory:

```
┌─────────────────────────────────────────────────────────────┐
│ QUANTIZATION PRECISION LEVELS                               │
│                                                             │
│  FP32 (32-bit float)  →4 bytes per parameter │
│  FP16 (16-bit float) →  2 bytes per parameter             │
│  BF16 (16-bit bfloat) →  2 bytes per parameter             │
│  INT8 (8-bit integer) →  1 byte per parameter             │
│  INT4 (4-bit integer) →  0.5 bytes per parameter          │
│ INT2 (2-bit integer) →  0.25 bytes per parameter │
│                                                             │
│  70B model memory requirements:                            │
│  FP32: 280 GB FP16: 140 GB   INT8: 70 GB   INT4: 35 GB │
└─────────────────────────────────────────────────────────────┘
```

The goal: smaller/faster with minimal quality loss.

---

## 2. Quantization Types

### Post-Training Quantization (PTQ)

Train model normally, then quantize afterward. No retraining needed.

```python
# INT8 PTQ with bitsandbytes
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
    llm_int8_has_fp16_weight=False
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=quantization_config,
    device_map="auto"
)
```

### INT4 Quantization (QLoRA-style)

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype="bfloat16",
    bnb_4bit_quant_type="nf4", # 4-bit NormalFloat
    bnb_4bit_use_double_quant=True # Nested quantization
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=quantization_config
)
```

---

## 3. AWQ — Activation-Aware Weight Quantization

AWQ identifies weights that are "important" and preserves them at higher precision:

```bash
# Install AWQ
pip install autoawq

# Quantize a model with AWQ
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_path = "meta-llama/Llama-3.1-8B-Instruct"
quant_path = "llama-3.1-8b-awq"

model = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Calibrate with a few samples
quant_config = {
    "zero_point": True,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM"
}

model.quantize(tokenizer, quant_config=quant_config)
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)
```

**AWQ advantages:**
- Better quality than naive INT4
- Preserves important weights at higher precision
- Good for inference, not training

---

## 4. GPTQ — Generative Pretraining Quantization

GPTQ quantizes layer-by-layer, minimizing reconstruction error:

```bash
pip install auto-gptq

# Quantize with GPTQ
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer

model_path = "meta-llama/Llama-3.1-8B-Instruct"
quant_path = "llama-3.1-8b-gptq"

quantize_config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=True  # Activation-aware GPTQ
)

model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Calibrate with samples
model.quantize_model(tokenizer, [(sample1, None), (sample2, None)])
model.save_quantized(quant_path)
```

---

## 5. GGUF — llama.cpp Format

GGUF is llama.cpp's quantized format, optimized for CPU and low-memory inference:

```bash
# Download pre-quantized GGUF from Hugging Face
huggingface-cli download \
    TheBloke/Llama-3.1-8B-Instruct-GGUF \
    llama-3.1-8b-instruct-q4_k_m.gguf \
    --local-dir ./models

# Different quantization levels available:
# q2_k — 2-bit, very aggressive compression
# q3_k_m — 3-bit, medium compression
# q4_0   — 4-bit, old format
# q4_k_m — 4-bit with mixed precision
# q5_0   — 5-bit
# q5_k_m — 5-bit with mixed precision
# q8_0   — 8-bit, near-FP16 quality
```

```bash
# Serve GGUF with llama-server
./llama-server \
    -m ./models/llama-3.1-8b-instruct-q4_k_m.gguf \
    -c 4096 \
    -ngl 0   # No GPU needed (use -ngl 99 for GPU)
```

---

## 6. Comparing Quantization Methods

| Method | Format | Quality | Speed | Memory | Best For |
|--------|--------|---------|-------|--------|----------|
| FP16 | native | 100% | 1x | 1x | baseline |
| INT8 | PTQ | ~99% | ~0.9x | 0.5x | Good balance |
| INT4 (GPTQ) | GPTQ | ~97% | ~0.7x | 0.25x | Production serving |
| INT4 (AWQ) | AWQ | ~98% | ~0.75x | 0.25x | Better quality than GPTQ |
| INT4 (GGUF) | GGUF | ~97% | ~0.6x | 0.25x | CPU/local inference |
| INT2 | experimental | ~90% | ~0.4x | 0.125x | Experimental only |

---

## 7. Quantization Quality vs Cost

```
┌─────────────────────────────────────────────────────────────┐
│ QUANTIZATION DECISION MATRIX                                │
│                                                             │
│  If you have: Use: │
│  ───────────────────────────────────────────────────────── │
│  A100 80GB FP16 or INT8 (fits easily)          │
│  A10G 24GB             INT8 or Q4_K_M (AWQ/GPTQ)           │
│  T4 16GB               Q4_K_M (AWQ/GPTQ)                   │
│  Mac M3 Pro 36GB       GGUF Q4_K_M │
│  CPU only GGUF Q5_K_M or Q8_0 │
│                                                             │
│  Rule of thumb: │
│  INT8 when you have enough memory for FP16                 │
│  INT4 (Q4_K_M) when you need to fit in fewer GPUs          │
│  Never go below INT4 for production                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Quantize and Compare

Download a7B model, quantize it with both INT8 and INT4. Run the same prompts and compare outputs. Do you notice quality differences?

### Exercise 2: Memory Calculation

You have a 13B model and want to serve it on a single A10G (24GB). What quantization level do you need? Calculate the memory requirements for FP16, INT8, and INT4.

### Exercise 3: AWQ Pipeline

Build a pipeline that: (1) takes a base model, (2) calibrates with your domain data, (3) applies AWQ quantization, (4) saves to a quantized format, (5) serves with vLLM.

---

## Next Step

Continue to [batching-caching-performance.md](./batching-caching-performance.md) — making inference faster through batching and caching strategies.
