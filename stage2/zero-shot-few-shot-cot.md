---
title: "2A — Zero-Shot, Few-Shot, and Chain-of-Thought"
description: The three primary prompting paradigms — when to use each and how to combine them
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, zero-shot, few-shot, cot, chain-of-thought]
---

# 2A — Zero-Shot, Few-Shot, and Chain-of-Thought

**Module:** stage2/zero-shot-few-shot-cot.md  
**Goal:** Master the three primary prompting paradigms — when each applies and when to escalate.  
**Prerequisites:** stage1/next-token-prediction.md

---

## 1. The Three Paradigms

Prompting falls into three complexity levels, in order of sophistication:

```
Zero-shot   →  Give the model a task, no examples
Few-shot    →  Give 2-5 examples of the task
Chain-of-thought → Ask the model to reason step by step
```

More examples and reasoning = better answers, but higher token cost. The skill is knowing which level you need.

---

## 2. Zero-Shot Prompting

The simplest paradigm: give the model a task with no examples.

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": "Classify this log line as INFO, WARNING, or ERROR: "
                       "'Connection timeout on pod api-7f4b-x9pq2 after 30s'"
        }
    ]
)
```

The model uses its pre-trained knowledge to infer intent from the instruction. It works well when:
- The task is common (classification, translation, summarization)
- The instruction is unambiguous
- The model was trained on similar tasks

**When zero-shot fails:** Tasks that are rare, ambiguously specified, or require specific formats the model hasn't seen often.

---

## 3. Few-Shot Prompting

Give the model 2-5 examples of input-output pairs before asking your actual question.

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": """Classify the following log lines as INFO, WARNING, or ERROR.

Log: 'Pod api-7f4b-x9pq2 scheduled on node-3'
Label: INFO

Log: 'CPU usage at 78% on node-5'
Label: WARNING

Log: 'OOMKilled: process memory exceeded limit'
Label: ERROR

Log: 'ConfigMap kube-system/ingress-nginx updated'
Label: ?"""
        }
    ]
)
```

Few-shot works by letting the model:
1. Infer the task from the examples
2. Learn the output format from the examples
3. Apply that pattern to the new input

**The key insight:** Examples teach format and context better than descriptions. "Give me JSON" is ambiguous. Showing `{"severity": "WARNING"}` is unambiguous.

---

## 4. When Zero-Shot Beats Few-Shot

Counterintuitively, few-shot isn't always better:

| Scenario | Use Zero-Shot | Why |
|----------|--------------|-----|
| Task is well-defined and common | Yes | Model already knows the pattern |
| Examples would consume too many tokens | Yes | Zero-shot is more token-efficient |
| Task is simpler than the examples | Yes | Examples can confuse ("why so complex?") |
| Examples might anchor the model to wrong pattern | Yes | Model may copy style, not intent |

```python
# Zero-shot is sufficient here — the task is unambiguous
response = client.chat.completions.create(
    messages=[{"role": "user", "content": "Translate to French: 'The pod is running'"}]
)

# Few-shot is better here — the format is specific to your domain
response = client.chat.completions.create(
    messages=[{"role": "user", "content": """
Translate these Kubernetes terms to French:
'Pod' → 'Pod'
'Node' → 'Nœud'
'Deployment' → 'Déploiement'
'Service' → 'Service'
'ConfigMap' → '?':
"""}]
)
```

---

## 5. Chain-of-Thought (CoT) Prompting

Chain-of-thought asks the model to reason step by step before giving the answer.

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": """Our Kubernetes cluster has:
- 3 nodes, each with 8 CPU cores
- A deployment running 6 replicas
- Each pod requests 2 CPU cores

Can we schedule all pods? Work through this step by step."""
        }
    ]
)
```

Without CoT, the model might say "yes, you can schedule all pods." With CoT, it reasons:
- Total CPU requested: 6 × 2 = 12 cores
- Total CPU available: 3 × 8 = 24 cores
- 12 < 24, so yes, all pods can be scheduled

**When CoT matters:**
- Multi-step reasoning (math, logic, planning)
- Tasks where the wrong answer is one misstep away from correct
- Complex calculations
- Debugging scenarios with multiple causes

**CoT is essential for agents (Stage 4)** — the model needs to show its reasoning so you can verify before it takes an action.

---

## 6. Zero-Shot CoT: Eliciting Reasoning Without Examples

A remarkable finding: simply adding "Let's think step by step" to a zero-shot prompt often elicits chain-of-thought reasoning without any examples.

```python
# Zero-shot CoT — model reasons without being shown how
response = client.chat.completions.create(
    messages=[{
        "role": "user",
        "content": """If the alert fires when error_rate > 5% and we're at 3%,
but latency_p99 > 500ms triggers regardless,
and current error_rate is 3% but latency_p99 is 800ms,
will the alert fire? Let's think step by step."""
    }]
)
```

This works because the model's pre-training included many examples of step-by-step reasoning, and the instruction "think step by step" activates that pattern.

---

## 7. Combining Few-Shot and CoT

For complex domains, combine few-shot examples WITH chain-of-thought:

```python
messages = [{
    "role": "user",
    "content": """You are a Kubernetes SRE assistant. For each incident, first
identify the affected components, then determine the likely root cause,
then suggest a remediation.

Example:
Incident: Pods in deployment api-server are CrashLoopBackOff.
Components: api-server deployment, pods, container configuration
Root cause: The application is crashing on startup, likely due to a
    missing environment variable that the init container sets.
Remediation: Check if the init container completed successfully with:
    kubectl describe pod <pod-name> | grep -A5 'Init:'

Incident: Service api-svc has no endpoints.
Components: ?
Root cause: ?
Remediation: ?"""
}]
```

The model learns: the format (components → root cause → remediation), the domain reasoning style, and the level of detail expected.

---

## 8. The Paradigm Decision Tree

```
┌─────────────────────────────────────────────────────────────┐
│ Is the task unambiguous and well-known to the model?       │
│ Yes → Zero-shot                                              │
│ No ↓                                                        │
│ Can you give 2-5 clear examples without exceeding context?  │
│ Yes → Few-shot                                               │
│ No ↓                                                        │
│ Does the task require multi-step reasoning?                  │
│ Yes → Chain-of-thought (zero-shot or few-shot)             │
│ No → Few-shot with clearer instructions                     │
└─────────────────────────────────────────────────────────────┘
```

**The real answer:** Just try zero-shot first. If it fails, add 1-2 examples. If it's still unreliable, add chain-of-thought. Iterate.

---

## Exercises

### Exercise 1: Choose the Right Paradigm

For each scenario, which paradigm would you use?

1. Extract structured data from a log line (no examples, just field names).
2. Parse a new domain-specific format you've defined (e.g., a custom incident report format).
3. Debug a Kubernetes networking issue that requires tracing through multiple components.
4. Translate technical Kubernetes terms to a non-technical explanation.
5. Check if a YAML configuration is valid Kubernetes YAML.

### Exercise 2: Token vs Quality Tradeoff

A colleague adds 20 examples to a few-shot prompt. What's the likely problem?

### Exercise 3: CoT Failure Mode

When would chain-of-thought reasoning make things worse, not better?

---

## Next Step

Continue to [system-prompts-roles.md](./system-prompts-roles.md) — setting context, constraints, and output format.
