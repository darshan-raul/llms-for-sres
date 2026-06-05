---
title: LLM Prep Curriculum
description: Zero to production-ready — a structured curriculum for DevOps/cloud engineers to master LLM engineering fundamentals
author: darshan
created: 2026-06-05
tags: [llm, ai, curriculum, devops, python, rag, agents, finetuning]
---

# LLM Prep Curriculum

**Goal:** Go from "AI is just ChatGPT" → building production RAG pipelines, agentic systems, and LLM-powered applications with engineering discipline.  
**Audience:** DevOps/cloud/SRE engineer who understands infrastructure, APIs, and automation — but has never formally studied ML.  
**Philosophy:** LLMs are infrastructure. They have cost models, failure modes, and operational characteristics. Learn them the same way you'd learn a database or a message queue.

---

## The Stack

| Layer | Role |
|-------|------|
| Python | Primary — AI/ML ecosystem is Python-first |
| Shell | Infra examples, CLI tooling, process scripting |
| API | OpenAI, Anthropic, local inference endpoints |

---

## Curriculum Overview

```
Stage 0  ........ AI/ML Foundations Bridge
Stage 1  ........ LLM Internals
Stage 2  ........ Prompt Engineering
Stage 3  ........ RAG Pipelines
Stage 4  ........ Agentic AI
Stage 5  ........ Fine-tuning
Stage 6  ........ LLM Application Development
Stage 7  ........ MLOps for LLMs
Stage 8  ........ AIOps & Production Patterns
```

---

## Stage 0 — AI/ML Foundations Bridge

> If you know infrastructure but never studied ML formally. This bridges "it works" to "how it learns."

### 0A — ML Foundations Bridge

| Module | Topics |
|--------|--------|
| ml-foundations-bridge | Supervised vs unsupervised vs RL, training vs inference, overfitting, features, labels |
| gradient-descent | What "learning" actually means — no math, just the mental model |
| neural-networks | Layers, weights, activations, loss functions — anatomy of a neural net |
| tokenization | How text gets broken into pieces, token budgets, cost implications |
| embeddings | Vectors representing meaning, cosine similarity, vector math |
| api-vs-open-source | Provider landscape: OpenAI, Anthropic, Cohere, local models |

**Why:** You've worked with trained systems before (Wazuh rules, SIEM correlations). ML models are rule systems that learn from data instead of being hand-written. This stage names what you already intuit.

**Status:** ⬜ Not started

---

## Stage 1 — LLM Internals

> Understand what you're actually calling when you send a prompt. Not academic — operational.

| Module | Topics |
|--------|--------|
| transformer-architecture | Attention mechanism, self-attention, why it matters operationally |
| next-token-prediction | How LLMs generate text, temperature, top-p, top-k |
| context-window | KV cache, attention span, positional encoding |
| pretraining-finetuning-rlhf | What each training phase does to the model |
| quantization | INT8, INT4, GGUF, GPTQ — why it matters for local inference |
| inference-cost-models | Tokens/second, memory bandwidth, throughput vs latency |

**DevOps angle:** The transformer is like a sophisticated, stateful API gateway — it has a context window (like a request buffer), generates responses token-by-token (like chunked transfer encoding), and can be quantized (like audio compression). Understanding internals lets you debug production issues that would otherwise look like black magic.

**Status:** ⬜ Not started

---

## Stage 2 — Prompt Engineering

> The craft of getting the right output from an LLM. Systematic, not trial-and-error.

| Module | Topics |
|--------|--------|
| zero-shot-few-shot-cot | Zero-shot, few-shot, chain-of-thought, tree-of-thought |
| system-prompts-roles | System prompts, roles, constraints, output formatting |
| prompt-patterns | Meta-prompting, self-consistency, reflexion patterns |
| structured-output | JSON schema, function calling, tool definitions |
| debugging-prompts | Why outputs fail, iteration strategies, systematic improvement |
| token-budgeting | Context length vs cost, truncation strategies, context management |

**DevOps angle:** Prompts are like ConfigMaps — small changes in wording have massive downstream effects. Same mental model as debugging misconfigured SIEM rules or Wazuh alerts.

**Status:** ⬜ Not started

---

## Stage 3 — RAG Pipelines

> Grounding LLM responses in your own data. This is the most common production LLM pattern.

| Module | Topics |
|--------|--------|
| retrieval-fundamentals | Dense vs sparse retrieval, BM25, hybrid retrieval concepts |
| embedding-models | OpenAI ada, Cohere, sentence-transformers, local embedding models |
| vector-databases | Pinecone, Weaviate, Qdrant, Chroma, pgvector — tradeoffs |
| chunking-strategies | Fixed-size, semantic, recursive, overlap — tradeoffs and when to use |
| hybrid-search | Combining dense + sparse for better recall |
| reranking | Cross-encoders, ColBERT, late interaction retrieval |
| evaluation-metrics | Retrieval metrics (Hit@K, MRR, NDCG), RAG metrics (faithfulness, answer relevance) |
| end-to-end-rag | Ingestion pipeline + query pipeline, with working code |

**DevOps angle:** RAG is like a sophisticated log aggregation pipeline — ingest (collect), chunk (parse), embed (index), store (search), retrieve (query). The same observability and reliability mindset applies.

**Status:** ⬜ Not started

---

## Stage 4 — Agentic AI

> LLMs that take actions, use tools, and plan across multiple steps.

| Module | Topics |
|--------|--------|
| tool-use-and-function-calling | Function calling, tool definitions, parallel execution, error handling |
| planning-and-reasoning | ReAct, Plan-and-Execute, task decomposition, reflection |
| multi-agent-systems | Supervisor, pipeline, parallel patterns, role assignment |
| memory-in-agents | Short-term, long-term, episodic memory, retrieval |
| autonomous-agents | Autonomy levels, safety constraints, OODA loop, human-in-loop |
| agent-evaluation | Task completion, safety, cost, reliability, eval datasets |
| production-agent-patterns | Observability, deployment, scaling, multi-tenant isolation |
| context-engineering | Context composition, relevance filtering, dynamic context |
| agent-harnesses | Testing frameworks, sandboxes, harness architectures |

**DevOps angle:** Agents are like event-driven automation (n8n workflows, Ansible playbooks) — but with a reasoning brain that decides the next step. You already understand orchestration, retries, and observability. Agents extend that to LLM-driven flows.

**Status:** ✅ Complete

---

## Stage 5 — Fine-tuning

> When to train instead of prompt. And how to do it without renting a GPU cluster.

| Module | Topics |
|--------|--------|
| when-to-finetune | Fine-tune vs prompt engineering vs RAG — decision framework |
| dataset-preparation | Instruction tuning data, preference pairs, DPO data curation |
| lora-qlora | LoRA intuition: rank, alpha, target modules — the mental model without the math |
| training-infrastructure | GPU memory requirements, distributed training, cloud GPU options |
| evaluation-benchmarks | MMLU, GSM8K, custom evals, golden datasets |
| production-finetuning-pipeline | Data curation → training → evaluation → deployment |

**DevOps angle:** Fine-tuning is like customizing a SIEM rule set — you start with a baseline (pre-trained model), add your domain-specific rules (training data), and tune until the signal-to-noise is right.

**Status:** ⬜ Not started

---

## Stage 6 — LLM Application Development

> Building real AI-powered applications — not demos.

| Module | Topics |
|--------|--------|
| llm-application-architecture | Patterns for structuring LLM apps, layered architecture, API gateway |
| api-design-and-ux | Streaming SSE, context management, error handling, feedback loops |
| ui-patterns | Chat interfaces, copilot patterns, dashboard widgets |
| multimodal-llm-apps | Vision models, document understanding, image processing |
| evaluation-of-llm-apps | Automated evals, LLM-as-judge, A/B testing, quality gates |
| safety-and-red-teaming | Prompt injection, jailbreaks, output filtering, guardrails |
| observability | Tracing, metrics, logging, OpenTelemetry for LLM apps |
| building-an-end-to-end-project | Kubernetes SRE Assistant — spec to production deployment |

**Status:** ✅ Complete

---

## Stage 7 — Inference & Serving (3 Parts)

> Self-hosted LLM infrastructure. vLLM, quantization, batching, and high-availability deployments.

This stage has three focused tracks:

### Stage 7 (Core) — Inference Fundamentals

| Module | Topics |
|--------|--------|
| vllm-tgi-serving-architectures | vLLM PagedAttention, TGI, llama.cpp, tensor parallelism, distributed serving |
| quantization-for-production | INT8, INT4, AWQ, GPTQ, GGUF — quality vs size tradeoff |
| batching-caching-performance | Continuous batching, KV cache, prefix caching, speculative decoding |
| local-vs-api-deployment | Self-hosted vs API cost, latency, privacy tradeoffs and hybrid approaches |
| model-registries-versioning | MLflow model registry, model cards, version metadata, lifecycle |
| canary-shadow-ab-deployments | Shadow mode, canary releases, A/B testing, automated rollback |
| autoscaling-high-availability | KEDA, HPA, queue management, graceful degradation, multi-AZ |

### Stage 7A — vLLM Deep Dive

> Deep dive into vLLM internals — for engineers who want to understand how it really works.

| Module | Topics |
|--------|--------|
| vllm-architecture-pagedattention | PagedAttention algorithm, KV cache blocks, 10-24x throughput explained |
| vllm-memory-management | GPU memory anatomy, profiling, OOM prevention, KV cache tuning |
| vllm-batching-scheduling | Continuous batching, chunked prefill, prefix caching internals |
| vllm-speculative-decoding | Draft models, K-token verification, 2-4x latency speedup |
| vllm-multi-node-distributed | TP/PP/Hybrid parallelism, NCCL, multi-node architectures |
| vllm-operator-k8s-integration | VLLMPermission CRD, KEDA, Flux GitOps, Helm for vLLM |

### Stage 7B — LLM Inference on Kubernetes

> Deploy and operate LLM inference on Kubernetes — the full production stack.

| Module | Topics |
|--------|--------|
| vllm-on-kubernetes | Pod specs, GPU resources, services, ingress, production checklist |
| kserve-triton-servers | InferenceService CRD, canary routing, Triton model ensembles |
| gpu-scheduling-resource-management | Device plugins, topology-aware scheduling, gang scheduling, VPA |
| networking-ingress-load-balancing | NGINX/Istio ingress, streaming, gRPC, load balancing strategies |
| helm-charts-gitops | Helm charts, Kustomize overlays, Flux and ArgoCD GitOps |
| cost-optimization-spot-instances | Spot instances, node pools, VPA right-sizing, FinOps |

**DevOps angle:** You've been doing K8s ops for years. Stage 7B shows you how to apply those same skills — scheduling, networking, GitOps, cost management — to LLM serving.

**Status:** ✅ Complete

---

## Stage 8 — MLOps Pipeline & CI/CD

> The pipeline that trains, evaluates, and improves LLM systems systematically.

| Module | Topics |
|--------|--------|
| data-management-llm-training | DVC data versioning, quality filtering, data lineage, reproducible pipelines |
| experiment-tracking | MLflow, W&B, hyperparameter search, experiment comparison |
| finetuning-pipelines-orchestration | LoRA/QLoRA training loops, Prefect orchestration, Kubernetes training jobs |
| prompt-versioning-ab-testing | Prompt registry, template versioning, A/B tests, gradual rollout |
| cicd-for-ai-quality-gates | GitHub Actions, automated eval on PR, quality gates, merge queue |
| automated-evaluation-frameworks | Comprehensive eval suites, LLM-as-judge, regression detection |
| model-retirement-rollback | Deprecation notices, graceful retirement, rollback procedures, archival |

**Status:** ✅ Complete

---

## Stage 9 — Operations & Reliability

> Running LLM systems with SRE discipline — cost, security, SLOs, incident response.

| Module | Topics |
|--------|--------|
| cost-management-routing-caching | Token budgets, semantic caching, model routing, spend alerts, chargeback |
| multi-tenant-isolation-quotas | Namespace isolation, quota enforcement, tenant-aware RAG, RBAC |
| observability-stack-llm | OpenTelemetry, Prometheus, Grafana dashboards, AI-specific metrics |
| incident-response-ai-failures | Hallucination incidents, prompt injection, quality regression, runbooks |
| slos-error-budgets-alerting | Quality SLOs, error budgets, burn rate alerts, on-call best practices |
| security-pii-data-residency | PII detection, GDPR, audit logging, data residency compliance |
| aiops-maturity-model | 5-level maturity model, self-assessment, roadmap building, continuous improvement |

**Status:** ✅ Complete

---

## Weekly Breakdown

```
Week  1-2:   Stage 0  (ML foundations bridge)              — 45 min/day
Week  3-4:   Stage 1  (LLM internals)                       — 45 min/day
Week  5-6:   Stage 2  (prompt engineering)                   — 60 min/day
Week  7-10:  Stage 3  (RAG pipelines)                       — 60 min/day
Week 11-14:  Stage 4  (agentic AI)                          — 75 min/day
Week 15-17:  Stage 5  (fine-tuning)                         — 60 min/day
Week 18-21:  Stage 6  (application development)              — 75 min/day
Week 22-24:  Stage 7  (inference & serving)                 — 60 min/day
Week 25-27:  Stage 8  (MLOps pipeline & CI/CD)              — 60 min/day
Week 28-30:  Stage 9  (operations & reliability)            — 60 min/day
Week 31+:    Build projects, go deeper on topics
```

## Status Summary

```
Stage 0  ✅  Complete   —  6 modules   ML foundations bridge
Stage 1  ✅  Complete   —  6 modules   LLM internals
Stage 2  ✅  Complete   —  6 modules   Prompt engineering
Stage 3  ✅  Complete   —  9 modules   RAG pipelines
Stage 4  ✅  Complete   —  9 modules   Agentic AI
Stage 5  ✅  Complete   —  6 modules   Fine-tuning
Stage 6  ✅  Complete   —  8 modules   Application development
Stage 7  ✅  Complete   —  7 modules   Inference fundamentals
Stage 7A ✅  Complete   —  6 modules   vLLM deep dive
Stage 7B ✅  Complete   —  6 modules   LLM inference on K8s
Stage 8  ✅  Complete   —  7 modules   MLOps pipeline & CI/CD
Stage 9  ✅  Complete   —  7 modules   Operations & reliability

Total: 12 stages, 83 modules ✅
```

**The one rule:** 1 concept + 1 code exercise > 1 weekend of 50 videos. Consistency over intensity.

---

## Checklist

### Foundation
- [ ] ML vocabulary: supervised vs unsupervised vs RL
- [ ] Gradient descent mental model — can explain "how models learn" without math
- [ ] Neural network anatomy: layers, weights, activations
- [ ] Tokenization: understand token budgets and cost implications
- [ ] Embeddings: vector representation of meaning, cosine similarity

### LLM Internals
- [ ] Transformer architecture: attention mechanism explained clearly
- [ ] Next-token prediction: temperature, top-p, top-k — know what each does
- [ ] Context window: KV cache concept, positional encoding
- [ ] Pre-training vs fine-tuning vs RLHF: what each phase does
- [ ] Quantization: INT8/INT4, GGUF, GPTQ — when to use

### Prompt Engineering
- [ ] Zero-shot, few-shot, chain-of-thought — know when to use each
- [ ] System prompts: structured output, role assignment, constraints
- [ ] Function calling / tool definitions — can define a tool for an LLM
- [ ] Token budgeting: can estimate prompt cost and manage context

### RAG Pipelines
- [ ] Embedding models: know the difference between OpenAI ada, Cohere, local
- [ ] Vector DB: have worked with at least one (Qdrant, Pinecone, or pgvector)
- [ ] Chunking: can choose the right strategy for a given document type
- [ ] End-to-end RAG: built one from scratch with working code
- [ ] RAG evaluation: Hit@K, MRR, faithfulness metrics

### Agentic AI
- [ ] Tool use: registered a custom tool and had an LLM call it
- [ ] ReAct pattern: implemented a reasoning loop
- [ ] Multi-agent: understand orchestration vs peer-to-peer patterns
- [ ] Memory: implemented short-term and long-term memory for an agent
- [ ] Production agent: error handling, retry, human-in-loop

### Fine-tuning
- [ ] Decision: know when to fine-tune vs prompt engineer vs RAG
- [ ] LoRA: can explain rank/alpha/target modules to a colleague
- [ ] Dataset: have prepared an instruction-tuning dataset
- [ ] Training: have run a fine-tune (even on a small model)
- [ ] Evaluation: can compare a fine-tuned model against baseline

### Application Development
- [ ] LangChain: built a chain with retrieval + generation
- [ ] LlamaIndex: used query engines for structured retrieval
- [ ] API integration: multi-provider routing with fallbacks
- [ ] Self-hosting: have run a local inference server (vLLM or llama.cpp)

### MLOps
- [ ] LLM evaluation: implemented LLM-as-judge for a custom metric
- [ ] Observability: tracing on a RAG or agent pipeline
- [ ] Prompt versioning: systematic A/B testing of prompts
- [ ] Cost management: token budgeting + caching in production

### AIOps
- [ ] Guardrails: input/output filtering in a production pipeline
- [ ] Safety: prompt injection defense in place
- [ ] Reliability: circuit breaker pattern on LLM calls
- [ ] Incident response: have a runbook for "LLM is hallucinating"
- [ ] Scaling: autoscaling based on token throughput

---

## Resources

| Resource | Type | URL |
|----------|------|-----|
| OpenAI API docs | Docs | https://platform.openai.com/docs |
| Anthropic API docs | Docs | https://docs.anthropic.com |
| LangChain docs | Docs | https://python.langchain.com/docs |
| LlamaIndex docs | Docs | https://docs.llamaindex.ai |
| vLLM docs | Docs | https://docs.vllm.ai |
| Hugging Face | Model hub | https://huggingface.co/models |
| Chroma vector DB | Open source | https://docs.trychroma.com |
| Qdrant | Open source | https://qdrant.tech/documentation |
| RAG evaluation survey | Paper | https://arxiv.org/abs/2403.00442 |
| OpenAI embedding docs | Docs | https://platform.openai.com/docs/guides/embeddings |
| DSPy | Framework | https://dspy.ai |

---

## Project Structure

```
llmforsres/
├── curriculum.md
├── README.md
├── stage0/                          (6 modules)
│   ├── README.md
│   ├── ml-foundations-bridge.md
│   ├── gradient-descent.md
│   ├── neural-networks.md
│   ├── tokenization.md
│   ├── embeddings.md
│   └── api-vs-open-source.md
├── stage1/                          (6 modules)
│   ├── README.md
│   ├── transformer-architecture.md
│   ├── next-token-prediction.md
│   ├── context-window.md
│   ├── pretraining-finetuning-rlhf.md
│   ├── quantization.md
│   └── inference-cost-models.md
├── stage2/                          (6 modules)
│   ├── README.md
│   ├── zero-shot-few-shot-cot.md
│   ├── system-prompts-roles.md
│   ├── prompt-patterns.md
│   ├── structured-output.md
│   ├── debugging-prompts.md
│   └── token-budgeting.md
├── stage3/                          (9 modules)
│   ├── README.md
│   ├── embedding-models.md
│   ├── vector-databases.md
│   ├── chunking-strategies.md
│   ├── rag-architectures.md
│   ├── rag-evaluation.md
│   ├── hybrid-search.md
│   ├── production-rag-patterns.md
│   ├── knowledge-graphs-rag.md
│   └── multimodal-rag.md
├── stage4/                          (9 modules)
│   ├── README.md
│   ├── tool-use-and-function-calling.md
│   ├── planning-and-reasoning.md
│   ├── multi-agent-systems.md
│   ├── memory-in-agents.md
│   ├── autonomous-agents.md
│   ├── agent-evaluation.md
│   ├── production-agents.md
│   ├── context-engineering.md
│   └── agent-harnesses.md
├── stage5/                          (6 modules)
│   ├── README.md
│   ├── when-to-finetune.md
│   ├── lora-and-qlora.md
│   ├── dataset-preparation.md
│   ├── training-pipeline.md
│   ├── evaluation-and-iteration.md
│   └── production-deployment.md
├── stage6/                          (8 modules)
│   ├── README.md
│   ├── llm-application-architecture.md
│   ├── api-design-and-ux.md
│   ├── ui-patterns.md
│   ├── multimodal-llm-apps.md
│   ├── evaluation-of-llm-apps.md
│   ├── safety-and-red-teaming.md
│   ├── observability.md
│   └── building-an-end-to-end-project.md
├── stage7/                          (7 modules)
│   ├── README.md
│   ├── vllm-tgi-serving-architectures.md
│   ├── quantization-for-production.md
│   ├── batching-caching-performance.md
│   ├── local-vs-api-deployment.md
│   ├── model-registries-versioning.md
│   ├── canary-shadow-ab-deployments.md
│   └── autoscaling-high-availability.md
├── stage7a/                         (6 modules)
│   ├── README.md
│   ├── vllm-architecture-pagedattention.md
│   ├── vllm-memory-management.md
│   ├── vllm-batching-scheduling.md
│   ├── vllm-speculative-decoding.md
│   ├── vllm-multi-node-distributed.md
│   └── vllm-operator-k8s-integration.md
├── stage7b/                         (6 modules)
│   ├── README.md
│   ├── vllm-on-kubernetes.md
│   ├── kserve-triton-servers.md
│   ├── gpu-scheduling-resource-management.md
│   ├── networking-ingress-load-balancing.md
│   ├── helm-charts-gitops.md
│   └── cost-optimization-spot-instances.md
├── stage8/                          (7 modules)
│   ├── README.md
│   ├── data-management-llm-training.md
│   ├── experiment-tracking.md
│   ├── finetuning-pipelines-orchestration.md
│   ├── prompt-versioning-ab-testing.md
│   ├── cicd-for-ai-quality-gates.md
│   ├── automated-evaluation-frameworks.md
│   └── model-retirement-rollback.md
└── stage9/                          (7 modules)
    ├── README.md
    ├── cost-management-routing-caching.md
    ├── multi-tenant-isolation-quotas.md
    ├── observability-stack-llm.md
    ├── incident-response-ai-failures.md
    ├── slos-error-budgets-alerting.md
    ├── security-pii-data-residency.md
    └── aiops-maturity-model.md
```
