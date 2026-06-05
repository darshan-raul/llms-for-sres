---
title: "5D — Training Pipeline"
description: The full LoRA/QLoRA training loop — setup, monitoring, checkpoints, and troubleshooting
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, training, training-loop, monitoring, checkpoints, troubleshooting]
---

# 5D — Training Pipeline

**Module:** stage5/training-pipeline.md  
**Goal:** Run a complete LoRA/QLoRA training pipeline — from setup to monitoring to checkpointing.  
**Prerequisites:** stage5/lora-and-qlora.md, stage5/dataset-preparation.md

---

## 1. The Training Stack

The standard stack for LoRA fine-tuning:

```
┌─────────────────────────────────────────────────────────────┐
│ FINE-TUNING STACK                                          │
│                                                             │
│  Framework:     Hugging Face PEFT                        │
│  Training: Hugging Face Transformers + Trainer        │
│  Quantization:  bitsandbytes (for QLoRA) │
│  Base model:    Hugging Face Hub or local │
│  Data:          JSONL or Parquet │
│  Compute:       Single GPU (QLoRA) or multi-GPU (LoRA)   │
└─────────────────────────────────────────────────────────────┘
```

**PEFT (Parameter-Efficient Fine-Tuning):** A library that makes LoRA, QLoRA, and other parameter-efficient methods easy to use with Hugging Face models.

---

## 2. Full QLoRA Training Script

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_quantized_model
from datasets import load_dataset
import bitsandbytes as bnb

#1. Load tokenizer
model_name = "meta-llama/Llama-3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 2. Load quantized base model (QLoRA: INT4 quantization)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,  # QLoRA:4-bit quantization
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,  # Double quantization for memory savings
    device_map="auto",
)

# 3. Configure LoRA
lora_config = LoraConfig(
    r=16,                           # rank
    lora_alpha=32,                  # scaling factor (2×rank)
    target_modules=[                # which layers to apply LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# 4. Apply LoRA to the quantized model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 83,886,080 || all params: 8,072,932,816 || trainable%: 1.038

# 5. Load and tokenize dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=2048,
        padding="max_length",
    )

dataset = load_dataset("json", data_files="training_data.jsonl")
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 6. Training arguments
training_args = TrainingArguments(
    output_dir="./lora_output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,  # Effective batch size = 4×4 = 16
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=100,
    eval_strategy="steps",
    eval_steps=100,
    save_total_limit=3,
    bf16=True,
    torch_compile=True,  # Compile for faster training
    report_to="tensorboard",
)

# 7. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
)

# 8. Train
trainer.train()
```

---

## 3. Monitoring During Training

Key metrics to watch:

```python
# TrainingArguments includes these logging options
training_args = TrainingArguments(
    logging_steps=10,      # Log every 10 steps
    eval_steps=100,        # Evaluate every 100 steps
    report_to="tensorboard",
)

# Key metrics in TensorBoard:
# - train/loss: training loss (should decrease)
# - train/learning_rate: learning rate schedule
# - eval/loss: validation loss (should track training loss)
# - eval/reward: if using reward modeling
```

**What to watch for:**

| Metric | Good Sign | Bad Sign |
|--------|---------|---------|
| train/loss | Decreasing steadily | Fluctuating wildly |
| eval/loss | Tracking train/loss | Much higher than train (overfitting) |
| train/loss vs eval/loss | Close together | eval >> train (overfitting) |
| learning_rate | Follows schedule | Spikes (unstable) |

---

## 4. Checkpointing and Saving

```python
# Models save to output_dir at save_steps intervals
# Checkpoints are saved as PEFT adapters (small files)

# Load a checkpoint for inference
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B",
    load_in_4bit=True,
    device_map="auto",
)

# Load the LoRA adapter from checkpoint
adapter_path = "./lora_output/checkpoint-500"
model = PeftModel.from_pretrained(base_model, adapter_path)

# Merge and save (optional — merges LoRA into base for faster inference)
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./lora_output/final_model")
```

**Checkpoint strategy:**
- Save every 100-500 steps
- Keep only the last 3 checkpoints (save disk space)
- Final model should be evaluated on the held-out test set

---

## 5. Troubleshooting Common Issues

```python
# PROBLEM: CUDA out of memory
# SOLUTION: Reduce batch size, increase gradient accumulation
training_args = TrainingArguments(
    per_device_train_batch_size=2,  # Reduce from 4
    gradient_accumulation_steps=8,  # Increase from 4
)

# PROBLEM: Loss is NaN
# SOLUTION: Reduce learning rate, check for inf in data
training_args = TrainingArguments(
    learning_rate=1e-4,  # Reduce from 2e-4
)

# PROBLEM: Model not learning (loss stays flat)
# SOLUTION: Increase rank, check data format, check learning rate
lora_config = LoraConfig(r=32)  # Increase from 16

# PROBLEM: Overfitting (eval loss >> train loss)
# SOLUTION: Increase dropout, reduce epochs, add more data
lora_config = LoraConfig(lora_dropout=0.1)  # Increase from 0.05
training_args = TrainingArguments(num_train_epochs=2)  # Reduce from 3

# PROBLEM: Model outputting garbage
# SOLUTION: Check data quality, check tokenizer, check for data contamination
```

---

## 6. Multi-GPU Training (for larger LoRA runs)

```python
# For LoRA (not QLoRA) on multiple GPUs
from transformers import DataParallel

# Or use DeepSpeed for more efficient multi-GPU
training_args = TrainingArguments(
    output_dir="./lora_output",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    bf16=True,
    deepspeed="ds_config.json",  # DeepSpeed config
)
```

```json
// ds_config.json
{
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {"device": "cpu"},
        "offload_param": {"device": "cpu"}
    },
    "bf16": {"enabled": true}
}
```

---

## 7. When Training Is Done

Training is done when:

```
✅ CHECKLIST:
─────────────────────────────────
• eval/loss has plateaued (no more improvement)
• eval/loss ≈ train/loss (no overfitting)
• Checkpoint saved at lowest eval/loss
• Test set evaluated (final quality check)
• Model saved as final adapter
• Sanity check: run inference on a few test examples
```

**The test set is your final quality gate.** If test performance is poor, the model isn't ready regardless of training metrics.

---

## Exercises

### Exercise 1: Interpret Training Logs

Your training log shows:
- Step 100: train/loss =1.2, eval/loss = 1.3
- Step 200: train/loss = 0.8, eval/loss = 0.85
- Step 300: train/loss = 0.5, eval/loss = 1.1
- Step 400: train/loss = 0.3, eval/loss = 1.3

What happened? What should you do?

### Exercise 2: Memory Calculation

You have a 7B model with QLoRA (INT4). Batch size 4, sequence length 2048. Estimate the GPU memory needed.

### Exercise 3: Checkpoint Decision

Your eval/loss was lowest at step 300, but you saved checkpoints at100, 200, 300, 400, 500. Which checkpoint do you use for inference?

---

## Next Step

Continue to [evaluation-and-iteration.md](./evaluation-and-iteration.md) — what to measure, how to iterate, and when to retrain.
