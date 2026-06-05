---
title: "7A-4 — vLLM Speculative Decoding"
description: Speculative decoding in vLLM — using small draft models to predict tokens and accelerate LLM inference 2-4x
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, speculative-decoding, draft-model, latency, inference-optimization]
---

# 7A-4 — vLLM Speculative Decoding

**Module:** stage7a/vllm-speculative-decoding.md  
**Goal:** Understand speculative decoding — using a small draft model to predict multiple tokens ahead, verifying them in parallel, and achieving 2-4x latency speedup.  
**Prerequisites:** stage7a/vllm-batching-scheduling.md

---

## 1. The Latency Bottleneck

LLM generation is autoregressive — each token depends on all previous tokens:

```
Token 1 → Token 2 → Token 3 → Token 4 → ... → Token N
  ↑         ↑         ↑         ↑
 Must wait Must wait Must wait Must wait
for prev   for prev  for prev  for prev
```

The GPU is idle most of the time — waiting for the next token to be computed before it can start the next forward pass.

```
┌─────────────────────────────────────────────────────────────┐
│ AUTOREGRESSIVE GENERATION — GPU IDLE TIME                   │
│                                                             │
│  Forward pass: ~50ms (for a 7B model on A100)              │
│  ┌────────────────────────────────────────────────────┐   │
│  │ Compute Token 1: ████ 50ms                         │   │
│  └────────────────────────────────────────────────────┘   │
│                           ↓ GPU idle until result ready    │
│  ┌────────────────────────────────────────────────────┐   │
│  │ Compute Token 2: ████ 50ms                          │   │
│  └────────────────────────────────────────────────────┘   │
│                           ↓ GPU idle                       │
│  ┌────────────────────────────────────────────────────┐   │
│  │ Compute Token 3: ████ 50ms                          │   │
│  └────────────────────────────────────────────────────┘   │
│                                                             │
│  For 100 tokens: 100 × 50ms = 5 seconds                    │
│  But GPU is IDLE ~40% of the time (waiting for results)  │
└─────────────────────────────────────────────────────────────┘
```

**Speculative decoding** solves this by using a small fast model to predict multiple tokens ahead, then verifying them all in parallel.

---

## 2. How Speculative Decoding Works

```
┌─────────────────────────────────────────────────────────────┐
│ SPECULATIVE DECODING — TWO-MODEL APPROACH                   │
│                                                             │
│  Draft model (small, fast): predict K tokens ahead         │
│  Target model (large, accurate): verify all K in ONE pass  │
│                                                             │
│  Step 1: Draft model generates K candidate tokens          │
│  ┌────────────────────────────────────────────────────┐   │
│  │ Draft: Token_101 → Token_102 → Token_103 → Token_104│   │
│  └────────────────────────────────────────────────────┘   │
│                          ↓ all K tokens ready simultaneously │
│  Step 2: Target model verifies all K in parallel           │
│  ┌────────────────────────────────────────────────────┐   │
│  │ Target verifies: [T_101✓][T_102✓][T_103✗][T_104✓] │   │
│  └────────────────────────────────────────────────────┘   │
│                          ↓ accept tokens 1,2,4; reject 3   │
│  Step 3: If token rejected, sample correct one from target │
│  Step 4: Continue from there                                │
│                                                             │
│  Speedup: If draft is right 70% of time, we do ~3.3x fewer│
│  target model forward passes = ~3.3x speedup              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. The Algorithm

```python
def speculative_decode(
    draft_model,
    target_model,
    prompt: list[int],
    max_new_tokens: int,
    gamma: int = 4,  # Number of draft tokens per round
) -> list[int]:
    """
    Speculative decoding algorithm.
    gamma = number of draft tokens to generate per round.
    """
    input_ids = prompt.copy()
    generated = []

    while len(generated) < max_new_tokens:
        # Step 1: Draft model generates gamma tokens autoregressively
        draft_tokens = []
        draft_probs = []
        draft_input = input_ids.copy()

        for _ in range(gamma):
            with torch.no_grad():
                logits = draft_model(draft_input)
                # Sample from distribution
                probs = F.softmax(logits[0, -1], dim=-1)
                token = torch.multinomial(probs, 1).item()
                draft_tokens.append(token)
                draft_probs.append(probs)
                draft_input.append(token)

        # Step 2: Target model evaluates ALL draft tokens in parallel
        # This is ONE forward pass with all gamma tokens as input
        with torch.no_grad():
            target_logits = target_model(torch.tensor([input_ids + draft_tokens]))

        # Step 3: Verify each draft token
        accepted = 0
        for i, (draft_tok, draft_prob) in enumerate(zip(draft_tokens, draft_probs)):
            target_prob = F.softmax(target_logits[0, len(input_ids) + i - 1], dim=-1)
            target_token_prob = target_prob[draft_tok].item()
            draft_token_prob = draft_prob[draft_tok].item()

            # Acceptance criteria: target probability >= draft probability
            # This ensures we don't hurt accuracy
            if target_token_prob >= draft_token_prob:
                accepted += 1
            else:
                # Rejection: sample from adjusted distribution
                # (the "bonus" token for the extra sampling step)
                adjusted_prob = (target_prob - draft_prob).clamp(min=0)
                adjusted_prob /= adjusted_prob.sum()
                rejected_token = torch.multinomial(adjusted_prob, 1).item()
                generated.append(rejected_token)
                break

        # Step 4: Accept all accepted tokens
        generated.extend(draft_tokens[:accepted])
        input_ids.extend(draft_tokens[:accepted])

        # If all draft tokens accepted, we get a "bonus" token
        if accepted == gamma:
            bonus_token = torch.multinomial(
                F.softmax(target_logits[0, -1], dim=-1), 1
            ).item()
            generated.append(bonus_token)
            input_ids.append(bonus_token)

    return generated
```

---

## 4. vLLM Speculative Decoding Configuration

```bash
# Enable speculative decoding in vLLM
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --speculative-model meta-llama/Llama-2-7b-hf \
    --num-speculative-tokens 5 \
    --speculative-disable-by-batch-size 4
```

```python
# In Python
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    speculative_model="meta-llama/Llama-2-7b-hf",  # Draft model
    num_speculative_tokens=5,                        # K draft tokens
    speculative_disable_by_batch_size=4,            # Disable spec decode
                                                     # when batch >= 4
)
```

```
┌─────────────────────────────────────────────────────────────┐
│ SPECULATIVE DECODING PARAMETERS                             │
│                                                             │
│  num_speculative-tokens (K):                               │
│  → 2-3:  Conservative (less speedup, less memory)        │
│  → 5-8:  Default (good balance)                           │
│  → 10+:  Aggressive (more speedup, risk of rejections)    │
│                                                             │
│  speculative-disable-by-batch-size:                         │
│  → Speculative decode has overhead; disable for large batch │
│  → 4: Disable when batch_size >= 4 (latency tradeoff)     │
│                                                             │
│  Draft model selection:                                    │
│  → Should be aligned with target (same tokenizer)         │
│  → 7B draft for 70B target is common                      │
│  → 1.3B draft for 7B target for ultra-low latency        │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Performance Analysis

```
┌─────────────────────────────────────────────────────────────┐
│ SPECULATIVE DECODING PERFORMANCE                            │
│                                                             │
│  Setup: Llama-2-70B target, Llama-2-7B draft               │
│                                                             │
│  ┌────────────────┬──────────────┬──────────────────────┐ │
│  │ Metric         │ Without Spec │ With Spec (K=5)      │ │
│  ├────────────────┼──────────────┼──────────────────────┤ │
│  │ Throughput     │ 15 tok/sec   │ 45 tok/sec (3x)     │ │
│  │ E2E latency    │ 5.2 sec      │ 2.1 sec (2.5x)       │ │
│  │ GPU util       │ 45%          │ 78%                   │ │
│  │ Memory overhead│ 0            │ +4GB (7B draft)       │ │
│  │ Accuracy       │ baseline     │ same (verified)       │ │
│  └────────────────┴──────────────┴──────────────────────┘ │
│                                                             │
│  Key insight: Speedup = K / (K - r) where r = rejection rate│
│  K=5, r=30% → Speedup = 5 / (5 - 1.5) = 5/3.5 = 1.43x   │
│  But throughput is K× better because verification is parallel│
└─────────────────────────────────────────────────────────────┘
```

---

## 6. When to Use Speculative Decoding

```
┌─────────────────────────────────────────────────────────────┐
│ SPECULATIVE DECODING — WHEN TO USE                          │
│                                                             │
│  ✅ USE WHEN:                                               │
│  → Latency matters more than throughput                    │
│  → Interactive applications (chat, autocomplete)           │
│  → Batch size is small (1-4)                              │
│  → Draft model is well-aligned with target                 │
│                                                             │
│  ❌ DON'T USE WHEN:                                         │
│  → High throughput, large batch sizes                    │
│  → Memory constrained (can't fit draft model)             │
│  → Draft model quality is poor (high rejection rate)       │
│  → Throughput is more important than latency               │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Implement Speculative Decoding

Implement the speculative decoding algorithm with a small draft model and larger target model. Measure speedup vs vanilla autoregressive decoding.

### Exercise 2: Tune K for Your Workload

Benchmark different values of K (2, 4, 8, 16) and measure latency and throughput. Find the optimal K for your workload.

### Exercise 3: Draft Model Selection

Compare using a 7B model as draft vs a 1.3B model as draft for a 70B target. What are the tradeoffs?

---

## Next Step

Continue to [vllm-multi-node-distributed.md](./vllm-multi-node-distributed.md) — scaling vLLM across multiple nodes with tensor and pipeline parallelism.
