---
title: "7D — Local vs API Deployment"
description: Self-hosted vs API-based LLM deployment — tradeoffs, cost models, latency, privacy, and when to choose each
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, deployment, self-hosted, openai-api, cost-model, latency, privacy]
---

# 7D — Local vs API Deployment

**Module:** stage7/local-vs-api-deployment.md  
**Goal:** Make the right deployment decision for your use case — self-hosted vs API providers.  
**Prerequisites:** stage7/vllm-tgi-serving-architectures.md

---

## 1. The Fundamental Decision

```
┌─────────────────────────────────────────────────────────────┐
│ LOCAL vs API — THE CORE TRADE-OFF                          │
│                                                             │
│  API (OpenAI, Anthropic, etc.):                            │
│  + No infrastructure management                            │
│  + Always access to latest models                         │
│  + Massive scale, low latency globally                     │
│  - Cost per token, can get expensive                      │
│  - Data leaves your network │
│  - No customization / fine-tuning control                  │
│                                                             │
│  LOCAL (vLLM, TGI, etc.):                                   │
│  + Full data privacy (no data leaves)                      │
│  + Flat cost (own the hardware)                            │
│  + Full control over model/versioning │
│  + Custom quantization and optimization │
│  - Requires GPU hardware and ops expertise │
│  - Limited by local hardware                               │
│  - Higher latency for small deployments │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Cost Model Comparison

### API Cost Model

```
┌─────────────────────────────────────────────────────────────┐
│ OPENAI / ANTHROPIC PRICING (example)                       │
│                                                             │
│  GPT-4o:                                                   │
│  $5.00 / 1M tokens (prompt)                               │
│  $15.00 / 1M tokens (completion)                          │
│                                                             │
│  GPT-4o-mini:                                              │
│  $0.15 / 1M tokens (prompt)                               │
│  $0.60 / 1M tokens (completion)                           │
│                                                             │
│  Claude3.5 Sonnet:                                         │
│  $3.00 / 1M tokens (prompt)                               │
│  $15.00 / 1M tokens (completion)                          │
│                                                             │
│  At1000 requests/day × 4000 tokens avg:                  │
│  =4M tokens/day × $5/1M = $20/day = $600/month          │
└─────────────────────────────────────────────────────────────┘
```

### Self-Hosted Cost Model

```
┌─────────────────────────────────────────────────────────────┐
│ SELF-HOSTED COST MODEL │
│                                                             │
│  A100 80GB rental: ~$2.50/hr (spot) or ~$3.50/hr (on-demand│
│  Assume24/7 running: $2.50 × 24 × 30 = $1,800/month      │
│                                                             │
│  But utilization matters:                                  │
│  If used8hrs/day at50% avg load:                         │
│  = $2.50 × 8 × 30 = $600/month                           │
│                                                             │
│  Break-even vs API: │
│  GPT-4o at $600/month = ~120M tokens/month │
│  If you use< 120M tokens/month → API is cheaper          │
│  If you use > 120M tokens/month → Self-hosted is cheaper   │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Latency Comparison

| Setup | Latency (p50) | Latency (p95) | Notes |
|-------|-------------|-------------|-------|
| OpenAI GPT-4o | ~1s | ~3s | Global CDN |
| Anthropic Claude | ~1.5s | ~4s | Good infrastructure |
| vLLM (A100, 8B) | ~100ms | ~300ms | Local, small model |
| vLLM (A100, 70B) | ~500ms | ~1.5s | Local, large model |
| llama.cpp (Mac M3) | ~2s | ~5s | CPU inference |
| vLLM (T4, 7B) | ~500ms | ~2s | Cheap GPU |

**Key insight:** For short, interactive queries, API latency is often acceptable. For long documents or batch processing, local throughput wins.

---

## 4. Privacy and Compliance

```
┌─────────────────────────────────────────────────────────────┐
│ DATA PRIVACY DECISION TREE                                  │
│                                                             │
│  Does your data contain PII or sensitive info?              │
│  │ │
│  ├─ YES → Local deployment required │
│  │        (or use API providers with zero-retention) │
│  │ │
│  └─ NO → API or local, depending on cost/ops factors │
│                                                             │
│  Are you subject to GDPR, HIPAA, SOC2?                    │
│  │                                                         │
│  ├─ YES → Local deployment strongly recommended │
│  │        (or dedicated API tiers with compliance) │
│  │                                                         │
│  └─ NO → API fine if cost/latency acceptable              │
└─────────────────────────────────────────────────────────────┘
```

**Data residency matters:**
- OpenAI/Anthropic: data processed in US (default)
- Some providers offer EU data residency
- Local: you control where data lives

---

## 5. The Hybrid Approach

Most production systems use both:

```python
class HybridLLMClient:
    """
    Route requests to local or API based on requirements.
    """
    def __init__(self):
        self.local_client = vLLMClient()
        self.api_client = OpenAIClient()

        # Simple requests → local (cheaper, private)
        # Complex reasoning → API (better quality)
        self.routing_rules = {
            "simple_classification": {"client": "local", "model": "llama-8b"},
            "complex_reasoning": {"client": "api", "model": "gpt-4o"},
            "code_generation": {"client": "api", "model": "gpt-4o"},
            "internal_kb_qa": {"client": "local", "model": "llama-8b"},
        }

    def chat(self, query: str, intent: str) -> str:
        route = self.routing_rules.get(intent, self.routing_rules["simple_classification"])

        if route["client"] == "local":
            return self.local_client.chat(query, model=route["model"])
        else:
            return self.api_client.chat(query, model=route["model"])
```

---

## 6. Decision Framework

```
┌─────────────────────────────────────────────────────────────┐
│ DEPLOYMENT DECISION MATRIX                                  │
│                                                             │
│  Choose API when:                                          │
│  + Team lacks GPU/infrastructure ops                       │
│  + Need latest models (GPT-4o, Claude 3.5)                │
│  + Low-to-medium volume (< 10M tokens/month) │
│  + Prototyping / early stage │
│  + Need global low-latency access                         │
│                                                             │
│  Choose Local when:                                        │
│  + Data privacy is critical                               │
│  + High volume (> 50M tokens/month)                        │
│  + Team has GPU infrastructure expertise │
│  + Need fine-tuned domain-specific models                 │
│  + Need custom quantization/optimization                  │
│                                                             │
│  Choose Hybrid when:                                       │
│  + Mix of simple and complex queries │
│  + Budget-constrained but quality-sensitive │
│  + Want local for internal data, API for general queries  │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Cost Analysis

Calculate the monthly cost for a product with 5000 daily active users, averaging 20 queries/user/day, at 500 tokens/query. Compare API (GPT-4o-mini) vs self-hosted (A100 spot).

### Exercise 2: Hybrid Router

Build a hybrid router that sends simple classification tasks to a local vLLM and complex reasoning tasks to an API provider.

### Exercise 3: Latency Benchmark

Benchmark the same prompt on both API and local vLLM. Measure TTFT (time to first token) and total time. At what output length does local win?

---

## Next Step

Continue to [model-registries-versioning.md](./model-registries-versioning.md) — managing model versions, registries, and the model lifecycle.
