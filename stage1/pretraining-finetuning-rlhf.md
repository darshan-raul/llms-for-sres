---
title: "1D — Pre-training, Fine-tuning, and RLHF"
description: What each training phase does to the model — pre-training, supervised fine-tuning, RLHF, and when each matters
author: darshan
created: 2026-06-05
tags: [stage-1, llm, pretraining, finetuning, rlhf, sft, training-phases]
---

# 1D — Pre-training, Fine-tuning, and RLHF

**Module:** stage1/pretraining-finetuning-rlhf.md  
**Goal:** Understand what happens to the model at each training phase — and why the same base model can behave completely differently after fine-tuning.  
**Prerequisites:** stage1/transformer-architecture.md, stage0/gradient-descent.md

---

## 1. The Three Phases of Training

Every capable LLM goes through three distinct training phases:

```
Phase 1: Pre-training      → Base model (knows language, general world knowledge)
Phase 2: Fine-tuning (SFT)  → Instruct model (follows instructions, answers questions)
Phase 3: RLHF               → Aligned model (helpful, harmless, honest)
```

Think of it like training an employee:

```
Pre-training:  University education (learns language, facts, reasoning)
              "This person has general knowledge"

Fine-tuning:  Job-specific training (learns to respond in Q&A format)
              "This person knows how to answer questions"

RLHF:         Culture fit / ethics training (learns preferences, safety)
              "This person knows what's appropriate to say"
```

Each phase modifies the model's weights differently and serves a different purpose.

---

## 2. Phase 1: Pre-training

Pre-training is the expensive part — done once on massive datasets (trillions of tokens) over weeks to months on thousands of GPUs.

**What happens:**
- The model learns to predict the next token
- Training data: internet-scale text corpus (Common Crawl, Wikipedia, books, code)
- Objective: **causal language modeling** (CLM) or **masked language modeling** (MLM)
- Cost: millions to tens of millions of dollars per training run

**What the model learns:**
- Language structure (grammar, syntax, semantics)
- World knowledge (facts, concepts, relationships)
- Reasoning patterns (logical chains in text)
- Code (if trained on code datasets)

**What the model doesn't learn:**
- How to follow instructions (it just continues text)
- Conversational format
- Safety / helpfulness preferences

**Base model behavior:** Given a prompt like "Write a poem about Kubernetes," a base model will continue the text in whatever style was common in its training data — it might write a poem, or it might write a technical article, or it might do something unexpected. It's a very powerful text predictor, but not a reliable assistant.

```
Examples of base models:
  Llama 2 base, GPT-3 base, Mistral base, PaLM base
  → Not what you use in ChatGPT. These are the raw models.
```

---

## 3. Phase 2: Supervised Fine-Tuning (SFT)

Supervised Fine-Tuning trains the model on human-written examples of desired behavior.

**What happens:**
- Take the pre-trained base model
- Train on a curated dataset of instruction-response pairs
- Each example: an instruction + the ideal response
- Cost: much cheaper than pre-training (days, not months)

**Typical SFT dataset structure:**
```json
{
  "instruction": "Explain what a PodDisruptionBudget is.",
  "input": "",
  "output": "A PodDisruptionBudget (PDB) limits the number of pods that can be disrupted..."
}
```

**What the model learns:**
- How to follow instructions
- Conversational format (Q&A, helpful responses)
- Task-appropriate output styles
- Domain knowledge reinforced (from pre-training)

**SFT dataset size:** Typically 10,000 to 100,000 examples. Quality over quantity matters enormously — this is why AI companies spend significant human effort on SFT data.

---

## 4. Phase 3: RLHF — Reinforcement Learning from Human Feedback

SFT produces a model that follows instructions, but RLHF is what makes it genuinely helpful, harmless, and honest. This is the phase that separates ChatGPT from a raw text predictor.

RLHF has three steps:

### Step 1: Collect Comparison Data
```json
[
  {
    "prompt": "How do I disable SELinux?",
    "responses": [
      "To disable SELinux, edit /etc/selinux/config...",
      "Here's an easy way: just run setenforce 0 as root..."
    ],
    "preference": "Response B is better (more concise)"  ← human label
  }
]
```

Humans compare two model responses and say which is better. You need tens of thousands of these comparisons.

### Step 2: Train a Reward Model
Train a separate model to predict the "human preference" score for any (prompt, response) pair. This reward model learns what humans consider "good."

### Step 3: Optimize Against Reward Model
Use **Proximal Policy Optimization (PPO)** — a reinforcement learning algorithm — to fine-tune the SFT model to maximize the reward model's score.

```
RLHF loop:
  SFT model generates response →
  Reward model scores it →
  PPO updates SFT model to generate higher-scoring responses →
  Repeat
```

**Why RLHF matters:** SFT can only learn from the examples it's shown. RLHF learns preferences — what humans prefer in general, not just for specific examples. This transfers to new situations.

**The result:** Models that are helpful (answer the question), harmless (refuse dangerous requests appropriately), and honest (express uncertainty, don't hallucinate confidently).

---

## 5. What Each Phase Produces

| Phase | Output | What Changed | Cost |
|-------|--------|-------------|------|
| Pre-training | Base model | Weights learned from scratch on raw text | $1M-$100M |
| SFT | Instruct model | Base weights fine-tuned on instruction data | $1K-$100K |
| RLHF | Aligned model | Instruct weights further optimized by RL | $1K-$500K |

**The key insight:** SFT and RLHF modify the same base model. This is why a fine-tuned Llama can be dramatically better than base Llama at specific tasks — the base weights are good, and the fine-tuning shapes behavior.

---

## 6. Why Fine-tuning vs Prompting vs RAG

This is the Stage 5 question in depth. Here's the quick version:

| Approach | What It Changes | Cost | Best For |
|---------|---------------|------|---------|
| Prompting | No weights changed, just input | Free | Quick iteration, testing, simple tasks |
| RAG | Extends what the model can access | Embedding + retrieval cost | Recent info, private documents |
| Fine-tuning | Changes model weights | Training + serving | Style, format, task-specific behavior |

**Fine-tuning changes what the model "wants" to do.** RAG changes what information it has access to. Prompting changes how it behaves in-context.

---

## 7. DPO: Direct Preference Optimization

PPO-based RLHF is complex and unstable. **DPO (Direct Preference Optimization)** is a simpler alternative that directly fine-tunes on preference data without a separate reward model.

```python
# DPO loss (simplified):
#   Push the model to generate preferred responses
#   Push the model away from rejected responses
#   In one training step, no separate reward model needed
```

DPO is now widely used because:
- Simpler implementation (no PPO needed)
- More stable training
- Comparable or better results to PPO RLHF

This is what Llama 3 and many modern models use for alignment.

---

## 8. The DevOps Mental Bridge

| Training Phase | DevOps Equivalent |
|---------------|------------------|
| Pre-training | Base OS image (ubuntu:22.04) — generic, needs config |
| SFT | Customizations applied to that image (your company's setup) |
| RLHF | Security policies, compliance rules, operational guidelines |
| Reward model | Canary analysis / human evaluation pipeline |
| Base model | Vanilla Kubernetes — works, but not production-ready |
| Instruct model | Configured Kubernetes — closer to production |
| Aligned model | Hardened Kubernetes — SOC2 compliant, audited |

---

## Exercises

### Exercise 1: Phase Identification

For each scenario, identify which phase is most relevant:

1. You want the model to learn your company's support ticket format.
2. You want the model to know about events that happened last week.
3. You want the model to stop giving dangerous instructions.
4. You want the model to learn how to write Python code.
5. You want the model to be more concise in its answers.

### Exercise 2: Base vs Instruct

A colleague says: "Base models are worse than instruct models, so we should always use instruct."

What's the counter-argument? When might you prefer a base model?

### Exercise 3: RLHF vs SFT

Why isn't SFT enough for making a helpful, safe AI assistant? What does RLHF add that SFT can't provide?

---

## Next Step

Continue to [quantization.md](./quantization.md) — running large models on smaller hardware.
