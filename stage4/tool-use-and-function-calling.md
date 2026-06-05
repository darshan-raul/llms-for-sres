---
title: "4A — Tool Use and Function Calling"
description: How agents use tools — function calling, tool definitions, parallel execution, and tool error handling
author: darshan
created: 2026-06-05
tags: [stage-4, agents, tool-use, function-calling, function-execution, tool-error-handling]
---

# 4A — Tool Use and Function Calling

**Module:** stage4/tool-use-and-function-calling.md  
**Goal:** Understand how agents use tools — from simple function calling to parallel tool execution.  
**Prerequisites:** stage2/structured-output.md (function calling basics), stage3/rag-architectures.md

---

## 1. What Makes an Agent an Agent

An agent is an LLM with three capabilities:

```
┌─────────────────────────────────────────────────────────────┐
│                    AGENT DEFINITION                         │
│                                                             │
│  LLM + Tool Use + Reasoning Loop = AGENT                   │
│                                                             │
│  LLM:            The "brain" — decides what to do           │
│  Tool Use:       The "hands" — acts on the world            │
│  Reasoning Loop: The "process" — thinks, acts, evaluates    │
└─────────────────────────────────────────────────────────────┘
```

A pure RAG system retrieves and generates. An agent **acts** — it runs kubectl commands, queries APIs, writes files, sends messages. Tool use is what separates an agent from a fancy search engine.

---

## 2. The Tool Use Loop

The agent loop is a cycle of reasoning and action:

```python
def agent_loop(query: str, tools: list, llm_client) -> str:
    messages = [
        {"role": "system", "content": f"You have access to these tools: {format_tools(tools)}"},
        {"role": "user", "content": query}
    ]

    max_iterations = 10
    for i in range(max_iterations):
        # 1. Model decides: think or respond?
        response = llm_client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=[tool.definition for tool in tools]
        )

        assistant = response.choices[0].message

        # 2. No tool call? The model is done — return the answer
        if assistant.tool_calls is None:
            return assistant.content

        # 3. Tool call — execute and feed results back
        for call in assistant.tool_calls:
            tool = find_tool(call.function.name, tools)
            result = tool.execute(json.loads(call.function.arguments))

            messages.append(assistant)  # the tool call
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result)  # tool output
            })

    return "Agent reached maximum iterations"
```

The loop continues until the model stops calling tools and produces a final response.

---

## 3. Defining Tools

A tool has three parts: name, description, and schema:

```python
def kubectl_get_pods(namespace: str = "default") -> dict:
    """
    Get the list of pods in a Kubernetes namespace.

    Args:
        namespace: The Kubernetes namespace to query. Defaults to 'default'.
    Returns:
        A dictionary with pod information including names, status, and restarts.
    """
    import subprocess
    result = subprocess.run(
        ["kubectl", "get", "pods", "-n", namespace, "-o", "json"],
        capture_output=True, text=True
    )
    return json.loads(result.stdout)

# Convert to tool definition for the LLM
def to_tool_definition(func) -> dict:
    import inspect
    sig = inspect.signature(func)
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "default": v.default if v.default != inspect.Parameter.empty else None}
                    for k, v in sig.parameters.items()
                },
                "required": [k for k, v in sig.parameters.items()
                             if v.default == inspect.Parameter.empty]
            }
        }
    }
```

---

## 4. Tool Definitions: The Art of Good Descriptions

The description is the model's only guidance for when to use a tool. Bad descriptions = wrong tool calls.

```python
# Bad description — too vague, no guidance
BAD = {
    "name": "get_pods",
    "description": "Get pod information"
}

# Good description — explains what it does, when to use it, what it returns
GOOD = {
    "name": "get_pods",
    "description": """Get the list of pods running in a Kubernetes namespace.

Use this when:
- User asks about pod status, health, or count
- User asks how many pods are running
- User asks which pods exist in a namespace

Does NOT use this for:
- Getting pod logs (use get_pod_logs)
- Getting pod events (use get_pod_events)
- Describing a specific pod in detail (use describe_pod)

Returns: JSON with pod name, status, ready state, restarts, age, and node."""
}
```

**The model reads the description. Make it unambiguous.**

---

## 5. Parallel Tool Execution

When tools don't depend on each other, run them in parallel:

```python
# Sequential (slow — waits for each tool)
for call in tool_calls:
    result = execute_tool(call)

# Parallel (fast — all at once)
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=5) as executor:
    futures = {
        executor.submit(execute_tool, call): call
        for call in tool_calls
    }
    results = {call: futures[call].result() for call in tool_calls}
```

**Why parallel matters:** If the agent calls 5 tools that each take 500ms, sequential = 2.5s, parallel = 500ms. Parallel execution dramatically reduces agent response time.

**Warning:** Only parallelize independent tools. If tool B takes the output of tool A, they must be sequential.

---

## 6. Tool Error Handling

Tools fail. The agent must handle errors gracefully:

```python
def execute_tool_with_error_handling(call, tool):
    try:
        result = tool.execute(**json.loads(call.function.arguments))
        return {
            "tool_call_id": call.id,
            "status": "success",
            "result": result
        }
    except ValidationError as e:
        return {
            "tool_call_id": call.id,
            "status": "error",
            "error": f"Invalid arguments: {e}",
            "hint": "Check the required parameters for this tool."
        }
    except subprocess.CalledProcessError as e:
        return {
            "tool_call_id": call.id,
            "status": "error",
            "error": f"Command failed: {e.stderr}",
            "hint": "The kubectl command failed. Check if the cluster is accessible."
        }
    except Exception as e:
        return {
            "tool_call_id": call.id,
            "status": "error",
            "error": str(e),
            "hint": "An unexpected error occurred. Try again or simplify the request."
        }
```

**The agent feeds these errors back to the LLM**, which can then decide: retry with different args, try a different tool, or report the failure.

---

## 7. Tool Use vs RAG: When Is Each Appropriate?

| Task | Approach | Why |
|------|----------|-----|
| "What is a PDB?" | RAG | Static knowledge retrieval |
| "Configure a PDB for my production namespace" | Agent | Needs to read current state, modify config |
| "Summarize this document" | RAG | Read-only retrieval |
| "Is my cluster healthy?" | Agent | Needs to query live state |
| "How do I debug OOMKilled?" | RAG | Knowledge-based answer |
| "Find the OOMKilled pods in my cluster" | Agent | Live state query + action |

**The rule:** If the answer requires reading current state or modifying the world, you need an agent. If the answer exists in static documents, RAG is faster and cheaper.

---

## Exercises

### Exercise 1: Identify the Tool

For each user request, which tool would you define?

1. "Delete the old test pods in the ci namespace"
2. "How many replicas does the api-deployment have?"
3. "Give me the events from the production namespace in the last hour"
4. "Scale the frontend deployment to 10 replicas"

### Exercise 2: Tool Description

A colleague writes this tool description:
```
"Get information about pods"
```

Rewrite it to be production-quality. What information would you add?

### Exercise 3: Parallel Safety

Which of these tool call sets can run in parallel?

1. `get_pod_logs(pod="api")` and `get_node_info(node="node-3")`
2. `get_pod_logs(pod="api")` and `get_deployment_scale(deployment="api")`
3. `kubectl_get(namespace="prod")` and `kubectl_get(namespace="staging")`

---

## Next Step

Continue to [planning-and-reasoning.md](./planning-and-reasoning.md) — reasoning loops, task decomposition, and ReAct patterns.
