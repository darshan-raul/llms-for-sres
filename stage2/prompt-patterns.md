---
title: "2C — Prompt Patterns"
description: Meta-prompting, self-consistency, reflexion — systematic patterns for hard problems
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, patterns, meta-prompting, self-consistency, reflexion]
---

# 2C — Prompt Patterns

**Module:** stage2/prompt-patterns.md  
**Goal:** Learn systematic patterns for improving LLM reasoning on hard problems.  
**Prerequisites:** stage2/system-prompts-roles.md

---

## 1. Beyond Basic Instructions

Basic prompting (instructions + examples) gets you maybe 70% of the way. Advanced patterns get you the last 30% — particularly on complex reasoning tasks where the model would otherwise take shortcuts or make subtle errors.

These patterns work by:
- Forcing the model to externalize its reasoning
- Having the model critique and verify its own output
- Generating multiple approaches and comparing them

---

## 2. Meta-Prompting: Prompt the Prompt

Meta-prompting gives the model a process to follow, rather than a specific task:

```python
# Instead of:
BAD = "Debug this Kubernetes issue: pods can't reach the internet."

# Use meta-prompting:
GOOD = """Before responding to any technical question:
1. Restate the problem in your own words to confirm understanding
2. List what you know for certain about the system state
3. Identify the minimum set of facts needed to diagnose
4. If any are missing, say what you need and why
5. Then provide analysis

Problem: Pods in namespace production can't reach the internet.
What I know: Pods were working yesterday. No config changes in git.
What I need: Output of 'kubectl get pods -n production' and
             'kubectl describe svc -n production'
"""
```

The meta-prompt ensures the model follows a reliable process rather than jumping to conclusions.

---

## 3. Self-Consistency: Ask Multiple Times, Pick the Majority

For complex reasoning, the model sometimes reaches different conclusions depending on how it approaches the problem. **Self-consistency** generates multiple reasoning paths and picks the most common answer.

```python
def self_consistent_query(prompt, model_client, n=3):
    """Generate n reasoning paths, return the majority answer."""
    responses = []

    for _ in range(n):
        response = model_client.chat.completions.create(
            messages=[{
                "role": "user",
                "content": f"""Think step by step. Then state your final answer.

{prompt}

Steps:"""
            }],
            temperature=0.5  # lower temp for more consistent reasoning
        )
        responses.append(response.choices[0].message.content)

    # Find the most common final answer
    # (in production, you'd parse structured output here)
    return responses, majority_vote(responses)
```

**When to use:**
- High-stakes decisions (incident severity, deployment risk)
- Problems where there's one clear right answer
- When you can verify the answer programmatically

**Tradeoff:** Costs n times the tokens. Use only when the problem justifies it.

---

## 4. Reflexion: Self-Critique and Revision

Reflexion has the model critique its own output and revise:

```
┌─────────────────────────────────────────────────────────────┐
│ Generate response                                           │
│                    ↓                                        │
│ Critique: What's wrong with this?                           │
│                    ↓                                        │
│ Revise response addressing critique                         │
│                    ↓                                        │
│ Second critique: Is this better?                            │
│                    ↓                                        │
│ Final answer (or iterate again)                              │
└─────────────────────────────────────────────────────────────┘
```

```python
messages = [
    {"role": "user", "content": """Task: Suggest a fix for this Kubernetes alert.

Alert: KubePodNotReady - Pod api-server-7f4b has been NotReady for 5 minutes

Steps:
1. First, give your initial diagnosis
2. Critique your own diagnosis — what might you be missing?
3. Revise based on your critique
4. Provide the final diagnosis and fix

Initial diagnosis:"""}
]

# The model generates → critiques → revises → final answer
```

**Reflexion is especially useful for:**
- Complex debugging where one approach might miss root cause
- Writing tasks where first drafts have predictable failure modes
- Any task where you can name the failure mode in advance

---

## 5. Tree-of-Thought: Explore Multiple Reasoning Branches

For problems with branching decisions, **tree-of-thought** explores multiple paths:

```python
# Instead of one linear chain:
LINEAR = "A → B → C → D → Answer"

# Explore branches and evaluate:
TREE = """
Option A: If X, then A1 → A2 → A3
Option B: If X, then B1 → B2 → B3
Option C: If Y, then C1 → C2 → C3

Evaluate which option leads to best outcome.
"""
```

```python
# Practical example: debug a multi-service outage
prompt = """Analyze this incident using a tree-of-thought approach.

The cluster has three services: api-gateway, auth-service, user-db.
All three are experiencing elevated latency simultaneously.

Branch 1: Root cause is api-gateway
  - api-gateway failure → auth and db both unreachable through it
  - Evidence for: api-gateway pods showing OOM
  - Evidence against: other services also on api-gateway are fine

Branch 2: Root cause is auth-service
  - auth-service blocking api-gateway requests
  - Evidence for: auth-service latency spiked first
  - Evidence against: user-db also slow even for direct queries

Branch 3: Root cause is user-db
  - db load causing cascade
  - Evidence for: db connection pool exhausted
  - Evidence against: db metrics don't show spike until after auth spike

Which branch is most likely? What evidence would confirm or deny?"""
```

Tree-of-thought is particularly valuable for **agentic systems (Stage 4)** where the agent needs to reason about multiple action paths before committing.

---

## 6. Generated Knowledge: Prompt the Model to Generate Relevant Facts

For tasks where the model might hallucinate specific facts, **generated knowledge** has it produce supporting facts first:

```python
# First: generate relevant knowledge
knowledge_prompt = """Before answering, generate 3-5 relevant facts
about Kubernetes pod scheduling that apply to this question:

Question: Why might a pod with adequate resources still be unschedulable?

Relevant facts:"""

# Model generates:
# 1. PodSecurityContext or security context constraints
# 2. Node affinity / pod affinity rules
# 3. Taints and tolerations
# 4. PVC bind failures (storage not available on any node)
# 5. DaemonSet conflict (pod can't be scheduled where DaemonSet exists)

# Then: use those facts to answer
messages = [
    {"role": "user", "content": f"""Based on these facts:
{generated_knowledge}

Answer the question:
{original_question}"""}
]
```

This works because generating facts first activates relevant knowledge in context, making the final answer more grounded.

---

## 7. Pattern Comparison Table

| Pattern | Use When | Tokens Overhead | Improvement |
|---------|---------|---------------|-------------|
| Meta-prompting | Process matters, not just answer | Low | Moderate |
| Self-consistency | Complex reasoning, one right answer | High (n×) | Significant |
| Reflexion | Predictable failure modes | Medium (2×) | Moderate |
| Tree-of-thought | Branching decisions | Medium-High | Significant |
| Generated knowledge | Domain facts at risk of hallucination | Medium | Moderate |

---

## Exercises

### Exercise 1: Choose the Right Pattern

For each scenario, which pattern would you use?

1. The model keeps giving wrong kubectl command flags.
2. A critical incident where you need the model to be as accurate as possible.
3. A complex multi-service debugging scenario with several possible root causes.
4. The model generates Kubernetes facts that might be wrong.

### Exercise 2: Design a Reflexion Prompt

Design a reflexion prompt for a task: generating Kubernetes incident postmortems. What should the model critique about its first draft?

### Exercise 3: Self-Consistency Cost

You're using self-consistency with n=5. Each response is ~500 tokens. What's the token cost vs a single query? If GPT-4o is $5/1M input, what's the extra cost per question?

---

## Next Step

Continue to [structured-output.md](./structured-output.md) — JSON schema, function calling, and tool definitions.
