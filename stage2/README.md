---
title: "Stage 2 — Prompt Engineering"
description: Curriculum stage 2 of llmforsres
author: darshan
created: 2026-06-05
tags: [stage-2]
---

# Stage 2 — Prompt Engineering

**Goal:** Learn the craft of getting the right output from an LLM. Systematic, not trial-and-error.

You've debugged misconfigured alerts, inconsistent YAML, and weird shell expansion edge cases. Prompt engineering is the same discipline — understanding what you wrote, what it actually does, and why it sometimes fails. Stage 2 gives you a systematic toolkit, not just vibes.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **Zero-Shot, Few-Shot, CoT** | The three primary prompting paradigms | Can choose the right paradigm for a given task |
| **System Prompts & Roles** | How to set context, constraints, and output format | Can write a system prompt that reliably constrains output |
| **Prompt Patterns** | Meta-prompting, self-consistency, reflexion | Can apply the right pattern to improve reasoning quality |
| **Structured Output** | JSON schema, function calling, tool definitions | Can define a tool and have an LLM call it correctly |
| **Debugging Prompts** | Why outputs fail, iteration strategies | Can systematically diagnose and fix a broken prompt |
| **Token Budgeting** | Context length vs cost, truncation strategies | Can estimate token count and manage context efficiently |

---

## Why These Matter

Prompts are like ConfigMaps — small changes in wording have massive downstream effects. A prompt that works in development fails in production because of edge cases you didn't anticipate. The same discipline you apply to ConfigMaps and alert rules applies to prompts:

1. Be specific about what you want
2. Handle edge cases explicitly
3. Test with realistic inputs
4. Version your prompts
5. Monitor outputs in production

---

## How Stage 2 Connects to Stage 3 (RAG Pipelines)

```
Stage 2: "How do I write a prompt that gets a good answer?"
Stage 3: "How do I give the LLM the right context to answer from?"

Prompt template (Stage 2) → Filled with retrieved context (Stage 3)
System prompt (Stage 2) → Sets the role and constraints for RAG answers
Token budgeting (Stage 2) → Determines how much context you can fit in the window
```

RAG pipelines are 50% retrieval, 50% prompting. A perfect retrieval system with a bad prompt produces bad answers. Stage 2 gives you the prompting half.

---

## What Comes Next

After completing Stage 2, you will have a systematic toolkit for writing prompts that reliably produce the output you need. Stage 3 then shows you how to ground those prompts in your own data via RAG.

---

## Quick Reference

- **Zero-shot** — give the LLM a task with no examples ("Translate this to French")
- **Few-shot** — give 2-5 examples of the task in the prompt
- **Chain-of-thought (CoT)** — ask the LLM to reason step by step
- **System prompt** — sets context, role, and constraints for the conversation
- **Function calling** — structured way for an LLM to invoke external tools
- **Token budget** — context window limit in tokens, not characters

---

## Status

- [ ] Zero-Shot, Few-Shot, Chain-of-Thought
- [ ] System Prompts & Roles
- [ ] Prompt Patterns
- [ ] Structured Output
- [ ] Debugging Prompts
- [ ] Token Budgeting
