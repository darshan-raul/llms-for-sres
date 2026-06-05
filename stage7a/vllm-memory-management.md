---
title: "7A-2 — vLLM Memory Management"
description: Memory management internals in vLLM — profiling GPU memory, preventing OOM, KV cache tuning, and memory-efficient serving configurations
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, memory-management, gpu, oom, kv-cache, profiling]
---

# 7A-2 — vLLM Memory Management

**Module:** stage7a/vllm-memory-management.md  
**Goal:** Master vLLM memory management — profile GPU memory usage, tune KV cache size, prevent OOM errors, and configure memory-efficient serving.  
**Prerequisites:** stage7a/vllm-architecture-pagedattention.md

---

## 1. GPU Memory Anatomy in vLLM

```
┌─────────────────────────────────────────────────────────────┐
│ GPU MEMORY ALLOCATION IN vLLM                              │
│                                                             │
│  Total GPU Memory (e.g., A100 40GB):                       │
│                                                             │
│  ┌──────────┬──────────┬───────────────────────┬────────┐ │
│  │ Weights  │ KV Cache │   CUDA/Kernel Memory   │ Free   │ │
│  │  FP16    │ (dynamic)│   (~2-4GB overhead)   │ Space  │ │
│  │ 14GB     │ up to    │                        │         │ │
│  │ (7B mod) │ 30GB     │                        │         │ │
│  └──────────┴──────────┴───────────────────────┴────────┘ │
│                                                             │
│  Weight memory: fixed after model load — doesn't grow      │
│  KV cache: grows/shrinks with request load                │
│  Free space: used for new allocations, cache, activations  │
│                                                             │
│  vLLM Goal: maximize KV cache while keeping room for      │
│  activations and CUDA overhead                             │
└─────────────────────────────────────────────────────────────┘
```

Key formula:
```
max_tokens_in_kv_cache = (total_gpu_memory - weights_memory - overhead)
                         / (2 * num_layers * hidden_size * dtype_bytes)
```

---

## 2. Profiling GPU Memory

```bash
# Check GPU memory with nvidia-smi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# Check with nvidia-smi in watch mode
watch -n 0.5 nvidia-smi

# Use pynvml for programmatic access
python3 -c "
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
info = pynvml.nvmlDeviceGetMemoryInfo(handle)
print(f'Used: {info.used / 1024**3:.2f} GB')
print(f'Free: {info.free / 1024**3:.2f} GB')
print(f'Total: {info.total / 1024**3:.2f} GB')
pynvml.nvmlShutdown()
"

# Use nvidia-query-gpu for scripting
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
```

```python
# vLLM memory profiling
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-hf")

# Access the model runner to inspect memory
runner = llm.llm_engine.model_executor.driver_worker.model_runner

# Print memory breakdown
print(f"Model weights: {runner.model_runner.modelWeightsMem() / 1024**3:.2f} GB")
print(f"KV cache blocks: {runner.block_manager.num_total_blocks()}")
print(f"KV cache memory: {runner.block_manager.num_total_blocks() * runner.block_manager.block_size * runner.getKVCacheBytes() / 1024**3:.2f} GB")
```

---

## 3. Configuring KV Cache Fraction

```bash
# Set KV cache memory fraction (0.0 to 1.0)
# Default: 0.9 (90% of GPU memory for KV cache)
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --gpu-memory-utilization 0.85  # Use 85% for KV cache

# Alternative: specify max model len (auto-calculates KV cache)
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --max-model-len 8192  # Limits context, increases batch throughput
```

```python
# In code: LLM class with memory tuning
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    gpu_memory_utilization=0.85,  # 85% for KV cache
    max_model_len=8192,           # Limit context to save memory
    block_size=16,                 # 16 tokens per KV cache block
    max_num_batched_tokens=8192,   # Max tokens in a single forward pass
    max_num_seqs=256,             # Max concurrent sequences
)
```

```
┌─────────────────────────────────────────────────────────────┐
│ gpu-memory-utilization vs max-model-len                    │
│                                                             │
│  gpu-memory-utilization = 0.9:                             │
│  → vLLM auto-calculates max_model_len based on memory     │
│  → Flexible, but context length varies with load            │
│                                                             │
│  max-model-len = 8192:                                      │
│  → Fixed context window, predictable memory usage          │
│  → Better for batching, consistent latency                 │
│  → If you know your max context needed, set it explicitly  │
│                                                             │
│  Best practice: set BOTH                                    │
│  → max-model-len for predictability                        │
│  → gpu-memory-utilization as safety margin (0.85)         │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Preventing OOM Errors

```python
class OOMProtection:
    """
    Strategies to prevent OOM in vLLM serving.
    """
    def __init__(self, llm: LLM):
        self.llm = llm

    def prewarm(self):
        """
        Pre-warm the model by running a few dummy requests.
        Forces memory allocation before serving real traffic.
        """
        dummy_text = "Hello, this is a test request for memory pre-warming."
        for _ in range(5):
            self.llm.generate([dummy_text])

    def adaptive_max_model_len(self, base_model_len: int, safety_fraction: float = 0.9):
        """
        Dynamically adjust max_model_len based on available memory.
        """
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        free_gb = info.free / 1024**3

        # Estimate memory per token based on model size
        # Rule of thumb: ~1 byte per parameter for KV cache in FP16
        model_params_billions = 7  # For 7B model
        bytes_per_token = model_params_billions * 1e9 * 2 / (1024**3)  # FP16

        max_tokens = int(free_gb * safety_fraction / bytes_per_token)
        recommended_len = min(base_model_len, max_tokens)

        print(f"Free GPU memory: {free_gb:.1f}GB")
        print(f"Recommended max_model_len: {recommended_len}")
        pynvml.nvmlShutdown()
        return recommended_len

    def monitor_memory(self):
        """
        Continuously monitor memory and log warnings.
        """
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        while True:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_pct = info.used / info.total * 100

            if used_pct > 95:
                print(f"🚨 WARNING: GPU memory at {used_pct:.1f}% — OOM risk!")
            elif used_pct > 85:
                print(f"⚠️  Memory at {used_pct:.1f}% — consider reducing batch size")

            time.sleep(5)
```

---

## 5. Multi-GPU Memory Splitting

```bash
# Tensor parallelism: split model across GPUs
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4  # Split across 4 GPUs

# Pipeline parallelism: layer-wise splitting
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --pipeline-parallel-size 2

# Combined (for 70B+ models)
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 2
```

```python
# Memory estimate for tensor parallelism
def estimate_tp_config(model_params_billions: float, dtype: str = "fp16"):
    bytes_per_param = {"fp16": 2, "fp32": 4, "bf16": 2, "int8": 1}[dtype]
    weights_gb = model_params_billions * bytes_per_param

    print(f"Model weights: {weights_gb:.1f} GB ({dtype})")
    print(f"Min GPUs needed (TP=1): {weights_gb / 80:.1f} (assuming 80GB A100)")
    print(f"With TP=2: {weights_gb / 2 / 80:.1f} GPUs needed")
    print(f"With TP=4: {weights_gb / 4 / 80:.1f} GPUs needed")

# Example: 70B model
estimate_tp_config(70, "fp16")
# Output:
# Model weights: 140.0 GB (fp16)
# Min GPUs needed (TP=1): 1.8 → need at least 2 GPUs
# With TP=2: 0.9 GPUs → 2 GPUs with TP=2
# With TP=4: 0.4 GPUs → 4 GPUs with TP=4
```

---

## 6. Memory Monitoring Dashboard

```yaml
# Prometheus alerting for vLLM memory
groups:
- name: vllm_memory_alerts
  rules:
  - alert: vLLMMemoryHigh
    expr: (gpu_memory_used_bytes / gpu_memory_total_bytes) > 0.90
    for: 5m
    labels:
      severity: warning
    annotations:
      summary: "vLLM GPU memory above 90%"

  - alert: vLLMMemoryOOMRisk
    expr: (gpu_memory_used_bytes / gpu_memory_total_bytes) > 0.95
    for: 1m
    labels:
      severity: critical
    annotations:
      summary: "vLLM GPU memory above 95% — OOM imminent"
```

---

## Exercises

### Exercise 1: Memory Profiling

Profile a vLLM deployment running a 7B model. Measure: (1) model weights memory, (2) KV cache memory at different batch sizes, (3) free memory under load.

### Exercise 2: OOM Recovery

Design an OOM recovery strategy: when OOM is detected, which sequences to preempt first (oldest? shortest? lowest priority?) and how to resume them.

### Exercise 3: Multi-GPU Scaling

Benchmark a 70B model with TP=1, TP=2, and TP=4. Measure throughput, latency, and memory utilization per GPU.

---

## Next Step

Continue to [vllm-batching-scheduling.md](./vllm-batching-scheduling.md) — continuous batching, prefix caching, and the vLLM scheduler internals.
