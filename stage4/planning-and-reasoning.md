---
title: "4B — Planning and Reasoning"
description: Task decomposition, ReAct, Plan-and-Execute, and reflection — how agents think through multi-step problems
author: darshan
created: 2026-06-05
tags: [stage-4, agents, planning, reasoning, react, task-decomposition, plan-and-execute]
---

# 4B — Planning and Reasoning

**Module:** stage4/planning-and-reasoning.md  
**Goal:** Understand how agents plan, decompose, and execute multi-step tasks — the reasoning patterns that make agents reliable.  
**Prerequisites:** stage4/tool-use-and-function-calling.md

---

## 1. Why Planning Matters

Without planning, agents are fragile — they take the first action that seems reasonable, without considering alternatives or anticipating obstacles.

```
No planning:
  User: "Debug the pod crash"
  Agent: → get_pod_logs(pod="api")
  Result: Shows logs, agent says "it looks like OOM"
  Problem: Agent never checked if other pods are affected, never verified resource limits

With planning:
  User: "Debug the pod crash"
  Agent: →
    1. get_pod_info(pod="api")  → What resources? What status?
    2. get_pod_events(pod="api")  → Any OOMKilled events?
    3. get_resource_limits(pod="api")  → What are the limits?
    4. analyze_and_suggest_fixes()  → Based on all findings
```

Planning is the difference between an agent that works on happy paths and one that handles real-world complexity.

---

## 2. Task Decomposition: Breaking Down Complex Goals

The first step in planning is **decomposition** — breaking a complex goal into manageable steps:

```python
def decompose_task(task: str, llm_client) -> list[str]:
    """
    Decompose a complex task into a sequence of sub-tasks.
    """
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Break this task into a sequence of numbered steps.
Each step should be a concrete action, not an abstract goal.

Task: {task}

Steps:"""
        }]
    )
    steps = parse_steps(response.choices[0].message.content)
    return steps

# Example decomposition:
# Input: "Debug why my Kubernetes cluster is slow"
# Output: [
#   "1. Check overall cluster CPU and memory usage",
#   "2. Identify pods with high resource usage",
#   "3. Check for pods in CrashLoopBackOff or pending state",
#   "4. Review recent events in the cluster",
#   "5. Check for resource quotas that might be throttling"
# ]
```

---

## 3. ReAct: Reasoning + Acting

**ReAct (Reason + Act)** is the foundational reasoning pattern for agents:

```
┌─────────────────────────────────────────────────────────────┐
│ ReAct Loop:                                                 │
│                                                             │
│  Think: What should I do next?                              │
│    ↓                                                         │
│  Act: Execute the tool call                                  │
│    ↓                                                         │
│  Observe: What did I get back?                              │
│    ↓                                                         │
│  Repeat until done                                          │
└─────────────────────────────────────────────────────────────┘
```

The key insight: **the model articulates its reasoning between actions**. This gives you visibility into what the agent is thinking, and lets you course-correct.

```python
def react_agent(query: str, tools: list, llm_client) -> str:
    messages = [
        {"role": "system", "content": f"""You are a Kubernetes SRE agent.
For each step, first THINK about what to do, then ACT by calling a tool.
Format:
THINK: [your reasoning]
ACT: [tool_name](argument=value)
"""},
        {"role": "user", "content": query}
    ]

    max_iterations = 15
    for _ in range(max_iterations):
        response = llm_client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=[t.definition for t in tools]
        )

        assistant = response.choices[0].message

        if assistant.tool_calls is None:
            # Final response — no more actions
            return assistant.content

        # Execute each tool call
        for call in assistant.tool_calls:
            tool = find_tool(call.function.name, tools)
            result = tool.execute(json.loads(call.function.arguments))

            messages.append(assistant)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": f"THINK: [Observation from tool]\n{json.dumps(result)}"
            })
```

**The trace looks like:**
```
THINK: The pod is in CrashLoopBackOff. I need to check the logs to see why.
ACT: kubectl_logs(pod="api-7f4b")
Result: [logs showing OOMKilled]
THINK: The pod was OOMKilled. I should check the resource limits and current usage.
ACT: kubectl_top_pod(pod="api-7f4b")
Result: [memory usage 2Gi, limit 2Gi]
THINK: The pod is at its memory limit. The OOMKilled is expected under load.
      I should suggest increasing the memory limit or scaling horizontally.
```

---

## 4. Plan-and-Execute: Plan First, Execute After

ReAct reasons between each step. **Plan-and-Execute** plans all steps upfront, then executes them:

```python
def plan_and_execute(task: str, tools: list, llm_client) -> str:
    # Phase 1: Plan
    plan_response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Create a plan to accomplish this task.
For each step, specify the tool to use and the goal of that step.

Task: {task}

Plan:"""
        }]
    )
    plan = parse_plan(plan_response.choices[0].message.content)

    # Phase 2: Execute plan
    context = ""
    for step in plan:
        tool_name, args, goal = step["tool"], step["args"], step["goal"]
        tool = find_tool(tool_name, tools)
        result = tool.execute(**args)
        context += f"\n\nStep: {goal}\nResult: {json.dumps(result)}"

        # Check: did this step achieve the goal?
        if not step_achieved_goal(result, goal):
            # Re-plan from here
            plan = extend_plan(plan, context)

    # Phase 3: Generate final response
    return llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"Task: {task}\n\nExecution context:\n{context}\n\nProvide the final answer."
        }]
    )
```

**Tradeoff:** Plan-and-Execute is more robust to mid-execution surprises (the re-plan step), but plans can become stale if early steps reveal new information. ReAct adapts immediately but gives less visibility into the full plan.

---

## 5. Reflection: Self-Correction

Agents make mistakes. **Reflection** has the agent evaluate its own actions and correct:

```python
def agent_with_reflection(query: str, tools: list, llm_client) -> str:
    messages = [...]
    execution_trace = []

    for iteration in range(10):
        response = llm_client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=[t.definition for t in tools]
        )

        if response.choices[0].message.tool_calls:
            # Execute tool
            for call in response.choices[0].message.tool_calls:
                result = execute_tool(call)
                execution_trace.append({"call": call, "result": result})
                messages.append(response.choices[0].message)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        else:
            # Check if the response is good
            reflection = llm_client.chat.completions.create(
                messages=[{
                    "role": "user",
                    "content": f"""Evaluate this response for correctness and completeness.

Query: {query}
Response: {response.choices[0].message.content}
Execution trace: {json.dumps(execution_trace)}

Is the response:
1. Correct? (addresses the query accurately)
2. Complete? (covers all aspects of the query)
3. Safe? (no harmful suggestions)

If any are No, explain what needs to be fixed."""
                }]
            )

            if is_satisfactory(reflection):
                return response.choices[0].message.content
            else:
                # Add reflection and ask for a better response
                messages.append(response.choices[0].message)
                messages.append({"role": "user", "content": reflection.choices[0].message.content})
```

---

## 6. The Three Reasoning Patterns Compared

| Pattern | Planning | Adapts Mid-Execution | Visibility | Best For |
|---------|---------|---------------------|------------|---------|
| ReAct | Between actions | Yes (immediately) | Medium (actions visible) | Interactive debugging |
| Plan-and-Execute | Upfront | Re-plans if needed | High (full plan first) | Complex, multi-step tasks |
| Reflection | After execution | Yes (corrects) | Medium | High-stakes tasks |

---

## Exercises

### Exercise 1: Decompose This Task

Decompose this task into 5-7 steps:
"Investigate and fix the high latency on my Kubernetes API server"

### Exercise 2: ReAct vs Plan-and-Execute

For each scenario, which reasoning pattern would you use?

1. The user asks an open-ended question with no clear answer path.
2. You need to explain the full plan to the user before starting.
3. Each step reveals new information that affects the next step.

### Exercise 3: Reflection Design

Design a reflection prompt for an agent that runs kubectl commands. What should it check after each action?

---

## Next Step

Continue to [multi-agent-systems.md](./multi-agent-systems.md) — multi-agent collaboration, role assignment, and orchestration.
