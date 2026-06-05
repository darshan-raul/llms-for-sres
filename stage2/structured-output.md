---
title: "2D — Structured Output"
description: JSON schema, function calling, and tool definitions — making LLMs produce machine-readable responses
author: darshan
created: 2026-06-05
tags: [stage-2, prompt-engineering, structured-output, function-calling, json-mode, tools]
---

# 2D — Structured Output

**Module:** stage2/structured-output.md  
**Goal:** Master the techniques for getting reliable, machine-readable output from LLMs.  
**Prerequisites:** stage2/prompt-patterns.md

---

## 1. Why Structured Output Matters

The moment you want to use an LLM output in an automated pipeline, you need it to be machine-readable. Free-form text is a nightmare to parse:

```
# What the model might say:
"The pod api-server-7f4b-x9pq2 is running fine, it has restarted 3 times
which is normal for a StatefulSet, the ready status is 2/2, CPU is at 45%
which is fine, memory is 800Mi out of 1Gi limit"

# What your pipeline needs:
{"name": "api-server-7f4b-x9pq2", "status": "Running", "restarts": 3, "ready": "2/2"}
```

Structured output turns an LLM from a text generator into a component in a pipeline.

---

## 2. JSON Mode: The Simplest Approach

Modern LLM APIs support **JSON mode** — the model is instructed to output valid JSON matching a schema.

```python
from openai import OpenAI
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "system",
            "content": """When analyzing pod status, respond ONLY with valid JSON
in this exact format. No markdown, no explanation, just JSON.

{
  "pods": [
    {
      "name": "string",
      "status": "Running | Pending | Failed | Unknown",
      "ready": "X/Y",
      "restarts": number,
      "issues": ["string"]
    }
  ],
  "cluster_health": "Healthy | Degraded | Critical"
}"""
        },
        {
            "role": "user",
            "content": "Analyze these pods: api-server-7f4b-x9pq2 (Running, 2/2, 0 restarts), "
                       "worker-9f3a-y2zb1 (Running, 1/2, 3 restarts), "
                       "db-primary-2x7c-z4ef (Pending, 0/1, 0 restarts)"
        }
    ],
    response_format={"type": "json_object"}  # enforces JSON, not just allows it
)

import json
result = json.loads(response.choices[0].message.content)
print(result["pods"][1]["issues"])  # → ["Not ready: 1/2 containers", "High restart count"]
```

**Key insight:** `response_format={"type": "json_object"}` (GPT-4o) or `response_format={"type": "json_schema", "schema": ...}` tells the model it MUST produce valid JSON, and constrains it to your schema.

---

## 3. Function Calling / Tool Use: Structured Tool Definitions

**Function calling** lets you define tools (functions) that the LLM can invoke. The LLM doesn't execute the function — it outputs a structured call that your application executes.

```python
# Define what the model can call
functions = [
    {
        "type": "function",
        "function": {
            "name": "get_pod_logs",
            "description": "Get logs from a Kubernetes pod",
            "parameters": {
                "type": "object",
                "properties": {
                    "pod_name": {
                        "type": "string",
                        "description": "Name of the pod"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Kubernetes namespace",
                        "default": "default"
                    },
                    "tail": {
                        "type": "integer",
                        "description": "Number of lines to show from the end",
                        "default": 100
                    }
                },
                "required": ["pod_name", "namespace"]
            }
        }
    }
]

# Model outputs structured call when appropriate
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Get the logs for the api-server pod in production namespace"}],
    tools=functions
)

# The model outputs:
# {
#   "tool_calls": [{
#     "id": "call_123",
#     "function": {
#       "name": "get_pod_logs",
#       "arguments": "{\"pod_name\": \"api-server\", \"namespace\": \"production\"}"
#     }
#   }]
# }

tool_call = response.choices[0].message.tool_calls[0]
if tool_call.function.name == "get_pod_logs":
    args = json.loads(tool_call.function.arguments)
    logs = get_pod_logs(**args)  # your code executes this
```

The model learns when to call tools based on the function definitions. This is the foundation of **agentic AI (Stage 4)**.

---

## 4. Function Calling vs JSON Mode: When to Use Which

| Feature | JSON Mode | Function Calling |
|---------|-----------|----------------|
| **Best for** | Getting structured data back | Triggering actions (tool calls) |
| **Constraints** | Output must match schema | Model decides WHEN to call (if appropriate) |
| **Use case** | Parsing, classification, extraction | Agents, automation pipelines |
| **Failure mode** | Invalid JSON (mitigated by json_object mode) | Model doesn't call when it should |
| **API support** | OpenAI, Anthropic, Google | OpenAI, Anthropic |

**Use JSON mode** when you want data extracted in a specific format from user input.

**Use function calling** when you want the model to trigger actions in your system.

---

## 5. Handling Tool Response: The Agent Loop

Function calling becomes powerful when you feed the tool result back to the model:

```python
# Step 1: Model decides to call a tool
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Check if the api-server pod is healthy"}],
    tools=functions
)

tool_call = response.choices[0].message.tool_calls[0]
args = json.loads(tool_call.function.arguments)

# Step 2: Execute the tool (in real code, this calls kubectl or your K8s API)
logs = get_pod_logs(**args)

# Step 3: Feed result back to the model
messages.append(response.choices[0].message)  # model's tool call
messages.append({
    "role": "tool",
    "tool_call_id": tool_call.id,
    "content": logs  # the tool's output
})

# Step 4: Model generates final response with tool result in context
final_response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages
)
```

This is the core of the **agent loop** — model reasons → calls tool → gets result → reasons more → generates answer.

---

## 6. Schema Design Principles

Good schemas make the model succeed:

```python
# Bad schema: vague, no guidance
BAD_SCHEMA = {
    "type": "object",
    "properties": {
        "result": {"type": "string"}
    }
}

# Good schema: specific, constrained, with examples
GOOD_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {
            "type": "string",
            "description": "2-3 sentence root cause diagnosis"
        },
        "severity": {
            "type": "string",
            "enum": ["critical", "high", "medium", "low"],
            "description": "Incident severity"
        },
        "affected_services": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of affected service names"
        },
        "next_steps": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
            "description": "Top 1-5 immediate actions to take"
        }
    },
    "required": ["diagnosis", "severity", "affected_services", "next_steps"]
}
```

**Schema design principles:**
- Always set `required` — tells model what's non-negotiable
- Use `enum` for fields with known valid values
- Add `description` on every field — this is the model's only guidance
- Keep `maxItems` on arrays — prevents verbose, unhelpful lists
- Nest only when necessary — flatter is better for reliability

---

## 7. Error Handling for Structured Output

Structured outputs can still fail. Plan for it:

```python
def get_structured_response(prompt, schema):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object", "schema": schema}
    )

    try:
        result = json.loads(response.choices[0].message.content)
        # Validate required fields present
        for field in schema.get("required", []):
            if field not in result:
                raise ValueError(f"Missing required field: {field}")
        return result

    except json.JSONDecodeError:
        # Model didn't output valid JSON — retry with stricter instruction
        return retry_with_fallback_prompt(prompt, schema)

    except (KeyError, ValueError) as e:
        # Valid JSON but missing fields — retry
        return retry_with_refined_prompt(prompt, schema, missing_field=str(e))
```

---

## Exercises

### Exercise 1: Design a Schema

Design a JSON schema for a Kubernetes incident triage response. It should capture:
- Incident summary (2-3 sentences)
- Affected namespace(s)
- Severity (critical/high/medium/low)
- Root cause (if identifiable)
- kubectl commands to verify diagnosis (up to 3)

### Exercise 2: JSON Mode vs Function Calling

For each scenario, which approach?

1. Extract structured data from a log line to insert into a database.
2. Have the model decide whether to restart a pod based on its current state.
3. Parse an alert into severity, affected service, and suggested remediation.
4. Generate a kubectl command to investigate a specific issue, then execute it.

### Exercise 3: Tool Call Latency

A colleague says: "Function calling adds latency — we should just parse free-form text instead."

What's the counter-argument? When might you agree?

---

## Next Step

Continue to [debugging-prompts.md](./debugging-prompts.md) — systematic approaches to fixing broken prompts.
