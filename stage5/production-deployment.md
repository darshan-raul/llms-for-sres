---
title: "5F — Production Deployment"
description: Serving fine-tuned models, adapter management, monitoring, and update strategies
author: darshan
created: 2026-06-05
tags: [stage-5, fine-tuning, deployment, model-serving, inference, monitoring]
---

# 5F — Production Deployment

**Module:** stage5/production-deployment.md  
**Goal:** Deploy fine-tuned models to production — serving, monitoring, and update strategies.  
**Prerequisites:** stage5/evaluation-and-iteration.md

---

## 1. From Checkpoint to Production

After training and evaluation, you have a PEFT adapter. There are two ways to serve it:

```
┌─────────────────────────────────────────────────────────────┐
│ ADAPTER MERGING vs ADAPTER INFERENCE │
│                                                             │
│ MERGED MODEL: │
│ • LoRA weights merged into base model weights │
│ • Single model file, like a standard LLM                  │
│ • Faster inference (no adapter lookup) │
│ • Larger file size                                        │
│                                                             │
│ ADAPTER INFERENCE:                                        │
│ • Base model stays frozen │
│ • LoRA adapter loaded at inference time                   │
│ • Smaller storage, can swap adapters dynamically │
│ • Slight overhead from adapter application │
└─────────────────────────────────────────────────────────────┘
```

**Recommendation:** Use adapter inference for most cases. The flexibility to swap adapters is worth the small overhead.

---

## 2. Serving with vLLM

vLLM supports PEFT adapters natively:

```python
from vllm import LLM, SamplingParams
from peft import PeftModel

# Load base model with vLLM
llm = LLM(
    model="meta-llama/Llama-3-8B",
    gpu_memory_utilization=0.85,
    max_model_len=4096,
)

# Load LoRA adapter
# (vLLM handles adapter application internally)
# Note: vLLM needs the adapter to be registered in the config

# Or use the PEFT-integrated approach:
llm = LLM(
    model="meta-llama/Llama-3-8B",
    peft_model_path="./lora_output/final_model",  # Path to adapter
    gpu_memory_utilization=0.85,
)
```

---

## 3. Serving with Text Generation Inference (TGI)

Hugging Face TGI supports LoRA adapters:

```bash
# Start TGI with LoRA adapter
docker run --gpus all \
 -p 8080:80 \
  -v $PWD:/data \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3-8B \
  --peft-model-id /data/lora_adapter \
  --quantize bitsandbytes
```

```python
# Client usage
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="meta-llama/Llama-3-8B",  # TGI ignores this, uses the loaded adapter
    messages=[{"role": "user", "content": "How do I create a PDB?"}]
)
```

---

## 4. Adapter Hot-Swapping

One of the biggest benefits of LoRA: dynamically swap adapters at runtime:

```python
class MultiAdapterServer:
    """
    Serve multiple LoRA adapters from a single base model.
    """
    def __init__(self, base_model: str, adapters: dict[str, str]):
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        self.adapters = {name: path for name, path in adapters.items()}
        self.current_adapter = None

    def switch_adapter(self, name: str):
        """Hot-swap the active adapter."""
        if name not in self.adapters:
            raise ValueError(f"Unknown adapter: {name}")

        self.current_adapter = name
        self.model = PeftModel.from_pretrained(
            self.base_model,
            self.adapters[name]
        )

    def generate(self, prompt: str, adapter_name: str = None) -> str:
        """Generate with a specific adapter."""
        if adapter_name:
            self.switch_adapter(adapter_name)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=256)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
```

**Use case:** One base model, different adapters for different tasks:
- `kubernetes-sre` adapter for cluster operations
- `cost-analysis` adapter for cost inquiries
- `incident-response` adapter for incident management

---

## 5. Monitoring Production Fine-tuned Models

Same metrics as general LLM monitoring, plus fine-tuning-specific ones:

```python
# Fine-tuning specific metrics
METRICS = {
    # Standard LLM metrics
    "requests_total": Counter("llm_requests_total"),
    "latency_p50": Histogram("llm_latency_seconds", buckets=[0.1, 0.5, 1, 2, 5]),
    "tokens_per_request": Histogram("llm_tokens_per_request"),

    # Fine-tuning specific
    "adapter_name": Label("adapter_name"),  # Which adapter handled this request
    "adapter_version": Label("adapter_version"),  # Version of the adapter
    "retrain_triggered": Counter("llm_retrain_triggered_total"),
}
```

**Key production metrics for fine-tuned models:**

| Metric | What It Tells You |
|--------|------------------|
| Quality score (user feedback) | Is the fine-tuned model actually better? |
| Task completion rate | Is the model completing the target task? |
| Error rate by adapter | Is a specific adapter failing more? |
| Latency by adapter | Is one adapter slower than others? |
| Fallback rate | How often are requests falling back to base model? |

---

## 6. Triggering Retraining

Fine-tuned models can degrade over time. Know when to retrain:

```
┌─────────────────────────────────────────────────────────────┐
│ RETRAIN TRIGGERS                                          │
│                                                             │
│  1. QUALITY DEGRADATION                                    │
│     User feedback drops, error rate increases │
│     → Model needs to learn new patterns                   │
│                                                             │
│  2. DISTRIBUTION SHIFT                                     │
│     Input distribution changes (new types of queries)      │
│     → Training data is no longer representative            │
│                                                             │
│  3. NEW CAPABILITIES NEEDED                                │
│     Product adds new features                             │
│     → New fine-tuning data needed                         │
│                                                             │
│  4. SCHEDULED REFRESH                                      │
│     Retrain quarterly regardless of metrics │
│     → Keeps model aligned with evolving data              │
└─────────────────────────────────────────────────────────────┘
```

---

## 7. A/B Testing Fine-tuned Models

Before full rollout, A/B test:

```python
def ab_test(adapter_name: str, traffic_percentage: float, duration_days: int):
    """
    A/B test a fine-tuned adapter against the base model.
    """
    config = {
        "adapter_name": adapter_name,
        "traffic_percentage": traffic_percentage,
        "duration_days": duration_days,
        "metrics": ["user_rating", "task_completion", "latency"]
    }

    # Route traffic
    router.configure_route(
        service="llm",
        route={
            f"adapter-{adapter_name}": traffic_percentage,
            "base-model": 1 - traffic_percentage
        }
    )

    # After duration, compare metrics
    results = query_metrics(
        start_time=datetime.now() - timedelta(days=duration_days),
        metrics=["user_rating", "task_completion"]
    )

    return analyze_ab_results(results)
```

**Typical A/B test:**10% traffic to fine-tuned model, 90% to base. Run for 1-2 weeks. If metrics improve significantly, roll out fully.

---

## 8. Update Strategy: Continuous Fine-tuning

Consider a continuous fine-tuning pipeline:

```
┌─────────────────────────────────────────────────────────────┐
│ CONTINUOUS FINE-TUNING                                     │
│                                                             │
│  Production data (verified good outputs)                   │
│       ↓                                                    │
│  Accumulate in feedback dataset                            │
│       ↓                                                    │
│  When dataset reaches threshold (e.g., 500 new examples)   │
│       ↓                                                    │
│  Retrain adapter with base + new data                     │
│       ↓                                                    │
│  Evaluate (test set + regression)                          │
│       ↓                                                    │
│  A/B test vs current production model │
│       ↓                                                    │
│  If improved: deploy. If not: investigate. │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Serving Decision

Your use case: 5 different Kubernetes domains, each needs a specialized adapter. 80% of traffic is from one domain.

What serving architecture do you use?

### Exercise 2: Retrain Decision

Your production metrics show:
- User satisfaction:4.1/5.0 (acceptable)
- Task completion: 82% (acceptable)
- BUT: Quality gradually declining over3 months

What do you do?

### Exercise 3: A/B Test Design

Design an A/B test for a fine-tuned model that generates Kubernetes manifests. What metrics do you track?

---

## Next Step

Stage 5 complete. Move to [stage6/README.md](../stage6/README.md) to start Stage 6 — LLM Application Development.
