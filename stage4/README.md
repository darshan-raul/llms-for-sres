---
title: "Stage 4 — Agentic AI"
description: Curriculum stage 4 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-4]
---

# Stage 4 — Agentic AI

**Goal:** Build LLMs that take actions, use tools, and plan across multiple steps.

An agent is an LLM with agency — it doesn't just answer questions, it reasons toward a goal, takes actions, observes results, and adjusts. Think of it as automation with a brain: n8n workflows + ChatGPT.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **Tool Use & Function Calling** | How agents interact with the world | Can register a tool and have an LLM call it reliably |
| **Planning & Reasoning** | ReAct, Plan-and-Execute, task decomposition | Can implement a reasoning loop for a goal-directed agent |
| **Multi-Agent Systems** | Orchestration, role assignment, inter-agent communication | Can design a multi-agent workflow with clear responsibilities |
| **Memory in Agents** | Short-term, long-term, episodic memory | Can implement all three memory types for a stateful agent |
| **Autonomous Agents** | Autonomy levels, safety constraints, OODA loop | Can design an agent with appropriate safety guardrails |
| **Agent Evaluation** | Task completion, safety, cost, reliability metrics | Can build an eval framework for production agents |
| **Production Agent Patterns** | Observability, deployment, scaling, multi-tenant | Can deploy a production-grade agent system |
| **Context Engineering** | Context composition, relevance filtering, dynamic context | Can optimize what goes into the context window |
| **Agent Harnesses** | Testing frameworks, sandboxes, harness architectures | Can build a harness for agent development and testing |

---

## Why These Matter

Agents are the next evolution of LLM applications. Simple Q&A (Stage 3) is static — the LLM answers and stops. Agents are dynamic — they take actions, loop, and adapt. This is where LLM applications start to look like real products: autonomous research, code generation pipelines, self-correcting workflows.

The DevOps parallel: agents are like Ansible playbooks or n8n workflows — but instead of pre-defined steps, the agent decides the next step based on the current state. You already understand orchestration, idempotency, and observability. Agents extend that to LLM-driven flows.

---

## How Stage 4 Connects to Stage 5 (Fine-tuning)

```
Stage 4: "The agent decides what tools to call and when"
Stage 5: "We train the agent to be better at that decision"

Agent tool-calling (Stage 4) → Fine-tuning can improve tool selection
ReAct pattern (Stage 4) → Training data for agent fine-tuning
```

If an agent consistently makes poor tool-calling decisions, fine-tuning on agent traces can improve it. Stage 5 gives you that option.

---

## What Comes Next

After completing Stage 4, you will have built agents that can reason, use tools, and take multi-step actions. Stage 5 then shows you how to improve agent behavior through fine-tuning when prompting alone isn't enough.

---

## Quick Reference

- **ReAct** — Reasoning + Acting: think about what to do, act, observe result, repeat
- **Tool use** — function calling lets the LLM invoke external APIs or code
- **Agentic loop** — observe → reason → act → repeat until goal reached
- **Human-in-loop** — pause for human approval on high-stakes actions
- **Multi-agent orchestration** — one agent coordinates others (like a foreman)
- **Context engineering** — what to put in the context window, not just how many tokens
- **Agent harness** — a testing/development framework for reliable agent execution

---

## Status

- [x] Tool Use & Function Calling
- [x] Planning & Reasoning
- [x] Multi-Agent Systems
- [x] Memory in Agents
- [x] Autonomous Agents
- [x] Agent Evaluation
- [x] Production Agent Patterns
- [x] Context Engineering
- [x] Agent Harnesses
