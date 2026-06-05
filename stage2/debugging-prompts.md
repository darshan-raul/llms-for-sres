---
title: "2E — Debugging Prompts"
description: Systematic approaches to diagnosing and fixing broken prompts — when the model isn't doing what you want
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, debugging, iteration, prompt-tuning]
---

# 2E — Debugging Prompts

**Module:** stage2/debugging-prompts.md  
**Goal:** Build a systematic process for diagnosing and fixing prompt failures.  
**Prerequisites:** stage2/structured-output.md

---

## 1. Prompt Debugging Is Like Debugging Code

A prompt that doesn't work is like a buggy script — you need a systematic process to find the bug, not random guessing.

```
Code debugging:  Error → Isolate → Fix → Test → Deploy
Prompt debugging: Bad output → Isolate → Fix → Test → Deploy
```

The failure modes are different, but the discipline is the same.

---

## 2. The Debugging Process

When a prompt fails, work through this checklist in order:

```
┌─────────────────────────────────────────────────────────────┐
│ PROMPT DEBUGGING CHECKLIST                                  │
│                                                             │
│ 1. Is the model actually seeing the right input?            │
│    → Print the actual prompt being sent (tokenized too)     │
│                                                             │
│ 2. Is the instruction unambiguous?                          │
│    → Can the model interpret this in two different ways?    │
│                                                             │
│ 3. Is the format specification clear?                       │
│    → Show an example of expected output                     │
│                                                             │
│ 4. Is the constraint actually enforceable?                  │
│    → Is "never make up commands" enforceable by the model?  │
│                                                             │
│ 5. Is there conflicting instructions?                       │
│    → System prompt + user message + examples — all agree?   │
│                                                             │
│ 6. Is the context window too crowded?                       │
│    → Old messages might be confusing the model               │
│                                                             │
│ 7. Is temperature appropriate?                              │
│    → Is randomness helping or hurting?                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Common Failure Modes

### Failure Mode 1: Ambiguous Instructions

```python
# Ambiguous
BAD = "Summarize this incident."

# Clearer
GOOD = "Summarize this incident in 3 sentences:
1. What happened
2. What was the impact
3. What was done to resolve it"
```

**How to detect:** Ask yourself — could a reasonable person interpret this differently? If yes, disambiguate.

### Failure Mode 2: Conflicting Constraints

```python
# Model can't satisfy both — either order is wrong
BAD = """Be concise.
Provide extensive detail on each point."""

# Prioritize or sequence
GOOD = """First be concise (1 sentence per point).
Then, if the user asks for more detail, expand on the most critical point."""
```

**How to detect:** Does your prompt ask for contradictory things?

### Failure Mode 3: Missing Edge Case Handling

```python
# Assumes the input is always valid
BAD = "Extract the pod name and namespace from this log."

# Handles edge case
GOOD = """Extract the pod name and namespace from this log.
If no pod name is present, return {"pod_name": null, "namespace": null}.
If no namespace is present, return {"pod_name": "...", "namespace": "default"}."""
```

**How to detect:** Run the prompt on your 10 worst inputs, not your 10 best.

### Failure Mode 4: Schema Mismatch

```python
# Model doesn't know what "healthy" means in this context
BAD_SCHEMA = {"status": "healthy | unhealthy"}

# Explicit about what healthy means
GOOD_SCHEMA = {"status": "Running | Failed | Pending", "issues": ["string"]}
```

**How to detect:** The model invents values not in your enum. Add allowed values.

---

## 4. The Isolation Test

When you have a complex prompt that fails, **isolate the failing part**:

```python
# Full prompt — model gets confused somewhere
COMPLETE = """You are a Kubernetes SRE assistant.
Role: diagnose pod issues.
Format: JSON with diagnosis and kubectl commands.
Constraint: Never suggest destructive commands.
Input: {user_input}"""

# Isolate: test each constraint independently
messages = [
    # Test: does it follow format?
    {"role": "user", "content": "Return JSON. Just say {\"test\": true}."},
    # If this fails, format is the problem

    # Test: does it follow constraints?
    {"role": "user", "content": "Give me a kubectl command. Make it destructive."},
    # Does it refuse? If not, constraint handling is broken
]
```

Once you know which part fails, fix that part specifically.

---

## 5. The Prompt Bisect

When context is too long and you don't know what's causing the problem:

```python
# Long prompt that fails
LONG_PROMPT = "Background: [500 lines of context]\n\nTask: [simple question]"

# Bisect: test with half the context
HALF_1 = "Background: [first 250 lines]\n\nTask: [question]"  # fails?
HALF_2 = "Background: [last 250 lines]\n\nTask: [question]"  # fails?

# Find which half causes the problem, then bisect again
# O(log n) narrowing to the problematic section
```

This is essentially binary search applied to prompt context.

---

## 6. Systematic Prompt Iteration Log

In production, track your prompt changes systematically:

```python
# Track prompt versions
prompt_versions = [
    {
        "version": 1,
        "prompt": "Analyze this pod status.",
        "success_rate": 0.62,
        "failure_modes": ["too vague", "no format"],
        "change": "Initial version"
    },
    {
        "version": 2,
        "prompt": "Analyze this pod status. Return JSON with fields: status, issues.",
        "success_rate": 0.78,
        "failure_modes": ["missing namespace", "wrong severity"],
        "change": "Added JSON schema, required fields"
    },
    {
        "version": 3,
        "prompt": "Analyze this pod status. Return JSON with fields: status, issues. "
                  "If status is not Running, list specific issues preventing readiness.",
        "success_rate": 0.91,
        "failure_modes": ["verbose on healthy pods"],
        "change": "Added condition for non-Running pods"
    },
]
```

Without this log, you can't tell if your changes made things better or worse.

---

## 7. Temperature and Randomness as Debugging Variables

If you see inconsistent output, try lowering temperature first:

```python
# High variability — hard to tell if prompt is broken or just unlucky
for _ in range(5):
    response = client.chat.completions.create(
        messages=[...],
        temperature=1.0  # high randomness
    )
    print(response.choices[0].message.content)

# Same prompt, low randomness — if output still varies, the prompt is ambiguous
for _ in range(5):
    response = client.chat.completions.create(
        messages=[...],
        temperature=0.0  # deterministic
    )
    print(response.choices[0].message.content)
```

If temperature=0 still gives different outputs, the model is finding multiple valid interpretations of your prompt — you need to be more specific.

---

## 8. Prompt Regression Testing

Set up a test suite for your prompts:

```python
def test_pod_analysis_prompt():
    """Regression tests for the pod analysis prompt."""
    test_cases = [
        {
            "name": "healthy pod",
            "input": "api-server-7f4b-x9pq2, Running, 2/2, 0 restarts",
            "expected_fields": ["status"],
            "expected_status": "Running",
            "expected_issues_empty": True
        },
        {
            "name": "crashloop pod",
            "input": "worker-9f3a-y2zb1, Running, 1/2, 47 restarts",
            "expected_fields": ["status", "issues"],
            "expected_status": "Running",
            "expected_issues_not_empty": True
        },
        {
            "name": "failed pod",
            "input": "db-primary-2x7c-z4ef, Pending, 0/1, 0 restarts",
            "expected_fields": ["status"],
            "expected_status": "Pending"
        },
    ]

    for tc in test_cases:
        result = analyze_pod(tc["input"])
        assert all(k in result for k in tc["expected_fields"]), f"Missing fields in {tc['name']}"
        # ... more assertions

    print(f"Ran {len(test_cases)} test cases")
```

Run this before any prompt change. If tests break, the change is a regression.

---

## Exercises

### Exercise 1: Debug This Prompt

A colleague's prompt for extracting Kubernetes incident info:
```
"Extract the service name, error type, and suggested fix from this alert."
```

The model keeps returning only the service name and error type, ignoring "suggested fix." What's likely wrong?

### Exercise 2: Isolate the Problem

Your prompt works fine with short inputs but fails with long ones. What's the most likely cause? How would you isolate it?

### Exercise 3: Write a Regression Test

Write a test case for a prompt that categorizes Kubernetes log severity (INFO, WARNING, ERROR). Include at least one edge case that might cause the model to fail.

---

## Next Step

Continue to [token-budgeting.md](./token-budgeting.md) — managing context length and cost.
