---
title: "0F — API vs Open Source Models"
description: Provider landscape: OpenAI, Anthropic, Cohere, local models — choosing the right model for a given use case
author: darshan
created: 2026-06-05
tags: [stage-0, llm, providers, openai, anthropic, local-models, open-source]
---

# 0F — API vs Open Source Models

**Module:** stage0/api-vs-open-source.md  
**Goal:** Understand the LLM provider landscape — what each provider offers, their tradeoffs, and how to choose.  
**Prerequisites:** stage0/embeddings.md

---

## 1. The Fundamental Tradeoff

```
API Models (OpenAI, Anthropic, etc.)
 Pros: Best quality, no infrastructure, easy to start
  Cons: Cost per token, data leaves your environment, rate limits

Open Source Models (Llama, Mistral, local, etc.)
  Pros: Free (self-hosted), data stays local, no rate limits
  Cons: Requires GPU infrastructure, lower quality (for now), operational overhead
```

The choice isn't permanent. Most production systems use both — API models for complex reasoning tasks, open-source for high-volume, low-latency, or privacy-sensitive tasks.

---

## 2. API Providers

### OpenAI

| Model | Context | Strengths | Best For |
|-------|---------|----------|----------|
| **GPT-4o** | 128K | Best overall quality, multimodal | Complex reasoning, code, analysis |
| **GPT-4 Turbo** | 128K | Fast, cheaper than GPT-4 | Production workloads |
| **GPT-3.5 Turbo** | 16K | Very fast, very cheap | Simple tasks, high volume |
| **o1** | 128K | Reasoning model, chain-of-thought | Hard problems, math, coding |

**Pricing (approximate):**
- GPT-4o: $5/1M input tokens, $15/1M output tokens
- GPT-4 Turbo: $10/1M input, $30/1M output
- GPT-3.5 Turbo: $0.50/1M input, $1.50/1M output

**DevOps parallel:** OpenAI is like AWS — fully managed, pay-per-use, easy to start, gets expensive at scale.

### Anthropic (Claude)

| Model | Context | Strengths | Best For |
|-------|---------|----------|----------|
| **Claude 3.5 Sonnet** | 200K | Best for long documents, coding | Code, analysis, long context |
| **Claude 3 Opus** | 200K | Highest quality | Complex reasoning, research |
| **Claude 3 Haiku** | 200K | Fast, cheap | Simple tasks, high volume |

**Key differentiator:** Claude has a longer context window (200K tokens) and is generally considered better at long-document tasks. Sonnet is the sweet spot for most production use.

**DevOps parallel:** Anthropic is like a premium managed service — slightly higher quality bar, longer context, better at following complex instructions.

### Google (Gemini)

| Model | Context | Strengths | Best For |
|-------|---------|----------|----------|
| **Gemini 1.5 Pro** | 1M (1 million!) | Massive context window | Long documents, video, audio |
| **Gemini 1.5 Flash** | 1M | Fast, cheap | High volume, long context |

**Key differentiator:** 1 million token context window — no one else comes close. Good for analyzing entire codebases or long documents in one shot.

### Cohere

| Model | Context | Strengths | Best For |
|-------|---------|----------|----------|
| **Command R+** | 128K | Good for RAG, tool use | Enterprise RAG, agents |
| **Command** | 128K | Fast, cheaper | Simpler tasks |

**Key differentiator:** Cohere is enterprise-focused, has excellent embedding models, and tool-use capabilities. Often the default for enterprise RAG.

---

## 3. Open Source Models

### The Big Players

| Model | Size | Strengths | Notes |
|-------|------|-----------|-------|
| **Llama 3.1 405B** | 405B params | Best open-source quality | Needs serious GPU |
| **Llama 3.1 70B** | 70B | Good quality, reasonable GPU | 1x H100 |
| **Mistral Large** | 123B | Good reasoning, French/German | Open AI competitor |
| **Mixtral 8x7B** | 46B total (8x7B experts) | Fast, MoE architecture | Good quality/speed tradeoff |
| **Qwen 2.5** | Various | Good coding, Chinese | Alibaba's model |
| **Phi-3** |3.8B | Tiny, runs on laptop | Good for simple tasks |

**Quantized versions** (GGUF, GPTQ) can run on much less GPU:
- Llama 3.1 70B at Q4_K_M → needs ~40GB VRAM (1x H100 or2x A100)
- Llama 3.1 70B at Q8_0 → needs ~70GB VRAM
- Mistral 7B at Q4_K_M → needs ~6GB VRAM (runs on a good laptop)

### Local Inference Options

| Tool | What It Does |
|------|-------------|
| **llama.cpp** | CPU/GPU inference for quantized models, no GPU needed for small models |
| **vLLM** | High-throughput GPU inference server, PagedAttention |
| **Ollama** | Easiest local inference, one command to run any model |
| **Text Generation Inference (TGI)** | Hugging Face's inference server |

For getting started: **Ollama** is the easiest. `ollama run llama3.1` and you have a running model.

For production: **vLLM** is the standard for high-throughput serving.

---

## 4. How to Choose

Use this decision framework:

```
┌─────────────────────────────────────────────────────────┐
│  Need best possible quality? │
│  Yes → GPT-4o or Claude 3.5 Sonnet (API) │
│  No ↓ │
│  Need data privacy / can't send data to third parties? │
│  Yes → Open source (local) │
│  No ↓                                                   │
│  High volume, simple tasks, cost-sensitive?              │
│  Yes → GPT-3.5 Turbo or Haiku (API) or Mistral 7B │
│  No ↓                                                   │
│  Very long documents (>100K tokens)? │
│  Yes → Gemini 1.5 Flash (API)                           │
│  No → Use the best model that fits your budget/infra     │
└─────────────────────────────────────────────────────────┘
```

**The practical answer for most teams:** Start with API (GPT-4o or Claude Sonnet) for development and evaluation. Add open-source for high-volume production paths once you know your traffic patterns.

---

## 5. Multi-Provider Routing

Mature production systems route requests between providers:

```python
def route_to_model(prompt: str, task_type: str) -> str:
    """Route to the right model based on task."""
    if task_type == "simple_qa":
        return "gpt-3.5-turbo"  # cheapest, fast enough
    elif task_type == "code_generation":
        return "claude-sonnet-4-20250514"  # best for code
    elif task_type == "long_document_analysis":
        return "gemini-1.5-flash"  # 1M token context
    else:
        return "gpt-4o"  # default: best quality
```

This is called **model routing** — directing requests to the most cost-effective model that can handle the task.

**DevOps parallel:** This is like service routing in microservices. You route `/api/orders` to the orders service and `/api/users` to the users service. Model routing routes by task type to the right model.

---

## 6. Cost Comparison Table

| Model | Input $/1M tokens | Output $/1M tokens | Relative Cost |
|-------|------------------|-------------------|---------------|
| GPT-4o | $5.00 | $15.00 | 1x (baseline) |
| GPT-4 Turbo | $10.00 | $30.00 | 2x |
| GPT-3.5 Turbo | $0.50 | $1.50 | 0.1x |
| Claude Sonnet | $3.00 | $15.00 | 0.8x |
| Claude Haiku | $0.25 | $1.25 | 0.05x |
| Gemini 1.5 Flash | $0.35 | $1.05 | 0.07x |
| Llama 3.1 70B (local) | $0 (infra only) | $0 (infra only) | ~$0.50/1M (GPU cost) |

For high-volume simple tasks, Haiku or GPT-3.5 Turbo are20x cheaper than GPT-4o. For context-heavy tasks, Gemini Flash is hard to beat on price.

---

## 7. The DevOps Mental Bridge

| API Models | DevOps Equivalent |
|------------|------------------|
| Rate limiting | API rate limits = service quotas |
| Token budget | Request size limits |
| Cost per token | Pay-per-request pricing |
| Model versioning | API versioning (gpt-4o vs gpt-4o-2024-05-13) |
| Open source models | Self-hosted services |
| vLLM / TGI | Application servers |
| Ollama | Local dev environment |
| Quantization | Resource-optimized deployments |

---

## Exercises

### Exercise 1: Choose the Right Model

For each scenario, which model would you choose?

1. A chatbot that answers questions about your internal Kubernetes runbooks. Quality matters, moderate volume.
2. A high-volume classification task that categorizes support tickets. Simple task, millions of requests per day.
3. Analyzing a 500-page PDF of compliance documentation. Need to extract specific information from anywhere in the document.
4. A coding assistant that reviews pull requests. High quality required.

### Exercise 2: Cost Estimate

You have 1 million user queries per day. Each query averages 100 tokens in, 50 tokens out.

Compare daily cost on:
1. GPT-3.5 Turbo
2. GPT-4o
3. Claude Haiku

(Use the pricing table above.)

### Exercise 3: API vs Local

A colleague says: "We should never use OpenAI — it's too expensive. We'll run everything locally."

What are the counter-arguments? When would you agree with them?

---

## Next Step

Stage 0 complete. Move to [stage1/README.md](../stage1/README.md) to start Stage 1 — LLM Internals.
