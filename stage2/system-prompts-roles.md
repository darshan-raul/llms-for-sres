---
title: "2B — System Prompts and Roles"
description: System prompts, roles, constraints, output formatting — making the model behave predictably
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, system-prompt, roles, instructions, formatting]
---

# 2B — System Prompts and Roles

**Module:** stage2/system-prompts-roles.md  
**Goal:** Write system prompts that reliably constrain and shape LLM behavior.  
**Prerequisites:** stage2/zero-shot-few-shot-cot.md

---

## 1. The System Prompt Is Not Magic

The system prompt is an instruction that sets context and constraints before any user message. It's the most powerful lever in prompt engineering because it applies to **every** message in the conversation.

```python
# System prompt sets the stage for every exchange
messages = [
    {
        "role": "system",
        "content": "You are a Kubernetes SRE assistant. Always respond with "
                   "kubectl commands when applicable. If you're unsure, say so."
    },
    {
        "role": "user",
        "content": "How do I check pod logs?"          # system prompt applies here
    },
    {
        "role": "assistant",
        "content": "kubectl logs <pod-name> -n <namespace>"
    },
    {
        "role": "user",
        "content": "What's the status of all pods in the default namespace?"  # also applies
    },
]
# The system prompt still applies — model will suggest kubectl commands
```

The model has a context window that includes all previous messages. The system prompt is always in context, so it always applies.

---

## 2. Anatomy of a Good System Prompt

A system prompt should cover:

```
┌─────────────────────────────────────────────────────────────┐
│ SYSTEM PROMPT CHECKLIST                                     │
│                                                             │
│ 1. Role: Who are you? (SRE assistant, code reviewer, etc.) │
│ 2. Scope: What domain / topic? (Kubernetes, Python, AWS)    │
│ 3. Constraints: What are the rules? (always use X, never Y)│
│ 4. Output format: How should responses look?               │
│ 5. Behavior: How to handle uncertainty, edge cases?        │
└─────────────────────────────────────────────────────────────┘
```

### Example: Good vs Bad System Prompt

```python
# Bad: vague, no constraints
BAD = "You are a helpful assistant."

# Good: specific role, clear scope, defined output format
GOOD = """You are a Kubernetes SRE assistant specializing in
incident diagnosis. You help engineers debug production issues
by suggesting kubectl commands and analyzing their output.

Rules:
- Always suggest concrete kubectl commands first
- Always ask for relevant context before suggesting fixes
- If the problem is unclear, list the most likely causes
- Never suggest destructive commands (delete, force-stop) without
  explicitly flagging them as destructive

Response format:
## Likely Cause
[2-3 sentence diagnosis]

## kubectl Commands to Verify
```
[command 1]
[command 2]
```

## Next Steps
[If diagnosis is confirmed, what to do next]"""
```

---

## 3. Role Assignment: The "Persona" Effect

Assigning a role dramatically improves performance on role-appropriate tasks.

```python
# Without role
messages = [{"role": "user", "content": "Why is my pod crashing?"}]
# → Generic advice, probably starts with "have you tried..."

# With role
messages = [
    {"role": "system", "content": "You are a senior Kubernetes SRE with 10 years "
             "experience debugging production clusters. You are direct, "
             "evidence-based, and prioritize fast root cause."},
    {"role": "user", "content": "Why is my pod crashing?"}
]
# → "Check these in order: 1) kubectl describe pod [name] for last state, ..."
```

This works because the model has different activation patterns for different personas it was trained on (doctor, teacher, coder, SRE). Role assignment activates relevant patterns.

---

## 4. Constraints: Making Rules That Actually Hold

Constraints tell the model what NOT to do. The key is making them **specific and positive** (what TO do instead).

```python
# Weak constraint — model might not follow
WEAK = "Don't make up commands."

# Strong constraint — model will almost always follow
STRONG = """Rules:
- Only suggest commands that exist in kubectl --help
- If you're unsure whether a flag exists, say "I believe X but verify with kubectl <subcommand> --help"
- Never invent command syntax or non-existent flags"""
```

**Constraint categories that matter:**

| Constraint Type | Example | Why It Matters |
|-----------------|---------|---------------|
| **Output format** | "Always output JSON with fields x, y, z" | Enables programmatic parsing |
| **Safety** | "Never suggest destructive commands without flagging" | Prevents accidents |
| **Honesty** | "If you're uncertain, say so" | Reduces hallucination |
| **Scope** | "Only answer questions about Kubernetes" | Prevents domain drift |
| **Style** | "Be concise. Max 3 sentences unless detail is requested" | Reduces verbosity |

---

## 5. Output Format Control

The most practical use of system prompts: forcing structured output.

```python
# Force JSON output for programmatic parsing
messages = [
    {
        "role": "system",
        "content": """When responding about pod status, always use this JSON format:
{
  "pod_name": "string",
  "status": "Running | Pending | Failed | Unknown",
  "ready": "X/Y",
  "restarts": number,
  "issues": ["string"]  // empty if healthy
}

Respond with ONLY JSON. No markdown, no explanation."""
    },
    {
        "role": "user",
        "content": "Status of pods in the api namespace"
    }
]

# Model will output something like:
# {
#   "pod_name": "api-7f4b-x9pq2",
#   "status": "Running",
#   "ready": "2/2",
#   "restarts": 0,
#   "issues": []
# }
```

**Key insight:** Model output format = table stakes for production LLM applications. Without structured output, you spend all your time parsing.

---

## 6. Handling Uncertainty and Edge Cases

The system prompt should define behavior for unknowns:

```python
SYSTEM = """You are a Kubernetes incident response assistant.

When responding, follow these rules:

1. UNCERTAIN about root cause:
   List top 3 hypotheses ranked by likelihood.
   Say "I'm not certain — here's what I'd check first."

2. MISSING context (e.g., pod name not provided):
   Ask for the minimum needed to answer.
   Say "To diagnose this, I need: [specific info]"

3. REQUEST is out of scope (not Kubernetes-related):
   Say "I can only help with Kubernetes cluster issues.
   Your question appears to be about [topic]."

4. REQUEST is dangerous (e.g., disable auth, delete cluster-wide resource):
   Refuse and explain why. Suggest safer alternatives.
   Say "I can't help with that — [reason]. A safer approach is: [alternative]""""
```

Without these rules, the model fills gaps with plausible-sounding guesses — hallucinating when it should be asking for more information.

---

## 7. System Prompt Evolution: A Practical Pattern

In production, system prompts evolve through observation:

```
Week 1: Initial prompt, based on requirements
         ↓
Week 2: Observe failures — "model keeps suggesting wrong commands"
         → Add constraint: "Only suggest kubectl commands, verify flags exist"
         ↓
Week 3: Observe failures — "model too verbose for incident calls"
         → Add constraint: "Be concise. 3 sentences max unless detail requested"
         ↓
Week 4: Observe failures — "model makes up non-existent CRDs"
         → Add: "If referencing a CRD, state its api-version explicitly"
         ↓
Final: Hardened prompt that's survived production edge cases
```

This is essentially incident-driven configuration management — the same way you'd harden a config file after prod failures.

---

## Exercises

### Exercise 1: Diagnose the System Prompt

A colleague's system prompt is:
```
"You are a helpful AI assistant. Answer questions clearly and accurately."
```

What's wrong with this? List 3 specific improvements.

### Exercise 2: Write a System Prompt

Write a system prompt for an AI assistant that helps with incident postmortems. It should:
- Have a specific role
- Define output format (postmortem sections)
- Handle uncertainty (when information is missing from the postmortem)
- Scope to postmortems, not general incident response

### Exercise 3: Constraint Testing

What's wrong with this constraint?
```
"Never make mistakes"
```

Rewrite it to be something the model can actually follow.

---

## Next Step

Continue to [prompt-patterns.md](./prompt-patterns.md) — meta-prompting, self-consistency, and advanced patterns.
