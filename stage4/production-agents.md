---
title: "4G — Production Agent Patterns"
description: Agent observability, deployment patterns, scaling, and real-world agent architectures
author: darshan
created: 2026-06-05
tags: [stage-4, agents, production, observability, deployment, scaling, opentelemetry, architecture]
---

# 4G — Production Agent Patterns

**Module:** stage4/production-agent-patterns.md  
**Goal:** Deploy production-grade agents — observability, scaling, and reliability patterns.  
**Prerequisites:** stage4/agent-evaluation.md

---

## 1. The Production Agent Gap

A working agent demo is not a production agent. Production requires:

```
Demo Agent:                    Production Agent:
───────────────────────  ──────────────────────────────
Single user                  Multi-user / multi-tenant
Happy path only             All edge cases handled
No cost tracking            Cost per request tracked
No observability            Full trace, metrics, logs
Sequential only             Parallel, async
Fixed tools                 Tools can be added/removed
No rollback                 Checkpoint + rollback
No rate limiting            Rate limiting + backpressure
Single agent                Agent orchestration
```

---

## 2. Agent Observability: The Full Trace

You need to see the complete reasoning + action trace:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger import JaegerExporter

trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(JaegerExporter())
)
tracer = trace.get_tracer(__name__)

@tracer.start_as_current_span("agent_loop")
def agent_loop_with_trace(query: str, tools: list, llm_client) -> str:
    span = trace.get_current_span()
    span.set_attribute("query", query[:200])  # truncate for privacy
    span.set_attribute("tool_count", len(tools))

    messages = [...]
    loop_count = 0

    while loop_count < MAX_LOOPS:
        loop_span = tracer.start_span(f"loop_{loop_count}")

        with tracer.start_as_current_span("llm_call"):
            response = llm_client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=[t.definition for t in tools]
            )

        span = trace.get_current_span()
        span.set_attribute("llm_tokens", response.usage.total_tokens)

        if response.choices[0].message.tool_calls:
            for call in response.choices[0].message.tool_calls:
                with tracer.start_as_current_span(f"tool_{call.function.name}") as tool_span:
                    tool_span.set_attribute("tool.name", call.function.name)
                    tool_span.set_attribute("tool.args", json.dumps(call.function.arguments)[:500])

                    result = execute_tool(call)
                    tool_span.set_attribute("tool.result_size", len(json.dumps(result)))
                    span.add_event("tool_result", {"tool": call.function.name, "size": len(json.dumps(result))})

                    messages.append(response.choices[0].message)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        else:
            return response.choices[0].message.content

        loop_count += 1

    return "Max loops exceeded"
```

**The trace gives you:**
- Every LLM call with input/output tokens
- Every tool call with arguments
- Every tool result with timing
- Where the agent spent time

---

## 3. Agent Metrics: What to Track

```python
# Key metrics for agent production
AGENT_METRICS = {
    # Volume
    "requests_total": Counter("agent_requests_total"),
    "requests_by_type": Counter("agent_requests_by_type", ["task_type"]),

    # Completion
    "task_completed": Counter("agent_task_completed"),
    "task_failed": Counter("agent_task_failed"),
    "task_max_loops": Counter("agent_task_max_loops"),

    # Latency
    "loop_duration": Histogram("agent_loop_duration_seconds", buckets=[0.1, 0.5, 1, 2, 5, 10]),
    "llm_call_duration": Histogram("agent_llm_call_duration_seconds", buckets=[0.1, 0.5, 1, 2]),
    "tool_call_duration": Histogram("agent_tool_call_duration_seconds", buckets=[0.1, 0.5, 1, 5, 10]),

    # Cost
    "tokens_used": Counter("agent_tokens_total", ["model", "type"]),  # type = input/output
    "estimated_cost": Counter("agent_estimated_cost_dollars"),

    # Quality
    "human_interventions": Counter("agent_human_interventions"),
    "safety_refusals": Counter("agent_safety_refusals"),
    "tool_errors": Counter("agent_tool_errors", ["tool_name"]),
}
```

---

## 4. Deployment Patterns

### Pattern 1: Stateless Agent Service

```
┌─────────────────────────────────────────────────────────────┐
│ stateless-agent-service                                     │
│                                                             │
│  API Request → Agent Executor → [Tools] → Response         │
│                    ↓                                        │
│              Redis (session state)                         │
│                    ↓                                        │
│              Postgres (memory)                             │
└─────────────────────────────────────────────────────────────┘
```

```python
class StatelessAgentService:
    def __init__(self, tools: list, session_store: Redis, memory: LongTermMemory):
        self.tools = tools
        self.session_store = session_store
        self.memory = memory

    def handle_request(self, request: dict) -> dict:
        session_id = request["session_id"]
        query = request["query"]

        # Load session state from Redis
        session = self.session_store.get(session_id)
        messages = session.get("messages", [])

        # Retrieve relevant memory
        memory_context = self.memory.retrieve(query)

        # Run agent
        result = agent_loop(query, self.tools, messages, memory_context)

        # Save updated session
        session["messages"] = result["messages"]
        self.session_store.set(session_id, session, ttl=3600)

        return result
```

### Pattern 2: Background Agent (Event-Driven)

```
Event (incident) → Queue → Agent Worker → Actions
                      ↓
                Human-in-loop (if needed)
                      ↓
                Result (Slack / Ticket)
```

```python
class BackgroundAgentWorker:
    def __init__(self, tools: list, queue: RabbitMQ, notification: NotificationService):
        self.tools = tools
        self.queue = queue
        self.notification = notification

    def run(self):
        while True:
            event = self.queue.get()

            # Run agent asynchronously
            result = agent_loop(event.task, self.tools)

            if result.requires_human_input:
                # Send to human for decision
                self.notification.send_for_approval(result.pending_actions)
            else:
                # Execute result
                self.execute_result(result)

            self.queue.ack(event)
```

---

## 5. Scaling Agents

Agents are stateful and can be slow. Scale carefully:

```python
# Horizontal scaling: multiple agent workers
# Each worker handles one request at a time (agents are stateful)
agent_pool = ThreadPoolExecutor(max_workers=10)  # 10 concurrent agents

# Rate limiting: don't overwhelm downstream services
rate_limiter = TokenBucketRateLimiter(
    rate=10,  # 10 tool calls per second
    capacity=50  # burst capacity
)

async def throttled_tool_call(tool, args):
    async with rate_limiter:
        return await tool.execute_async(args)

# Circuit breaker: if a tool is failing, stop calling it
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=30)
def kubectl_with_circuitbreaker(args):
    return kubectl(args)
```

---

## 6. Multi-Tenant Agent Isolation

In multi-tenant systems, agents must be isolated:

```python
class TenantAgent:
    """Agent isolated per tenant."""

    def __init__(self, tenant_id: str, tools: list, limits: TenantLimits):
        self.tenant_id = tenant_id
        self.tools = self.filter_tools(tools, tenant_id)  # filter by permissions
        self.limits = limits

    def filter_tools(self, tools: list, tenant_id: str) -> list:
        """Only allow tools this tenant has access to."""
        tenant_config = get_tenant_config(tenant_id)
        allowed_tools = tenant_config.get("allowed_tools", [])
        return [t for t in tools if t.name in allowed_tools]

    def run(self, query: str, cost_budget: float = None) -> dict:
        # Check cost budget
        if cost_budget and self.limits.max_cost_per_request < cost_budget:
            raise CostBudgetExceeded(f"Request exceeds budget: {cost_budget}")

        # Check rate limit
        if not self.limits.can_make_request():
            raise RateLimitExceeded(f"Rate limit exceeded for tenant {self.tenant_id}")

        # Run with tenant-scoped tools and limits
        return agent_loop(query, self.tools)
```

---

## 7. Continuous Improvement Loop

Production agents improve over time:

```
┌─────────────────────────────────────────────────────────────┐
│                 CONTINUOUS IMPROVEMENT                      │
│                                                             │
│  Production Traffic                                         │
│       ↓                                                     │
│  Collect Eval Data ← Evaluation Dataset                     │
│       ↓                                                     │
│  Run Evaluations (daily)                                   │
│       ↓                                                     │
│  Identify Degradation                                       │
│       ↓                                                     │
│  Fix: prompt update / tool fix / new constraint            │
│       ↓                                                     │
│  A/B deploy → Monitor → Promote                             │
│       ↓                                                     │
│  Production Traffic (improved)                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Observability Design

What spans and attributes would you track for an agent that investigates Kubernetes incidents?

### Exercise 2: Failure Recovery

Your agent makes a kubectl API call that times out. Design the error handling and recovery strategy.

### Exercise 3: Multi-Tenant Isolation

A tenant's agent accidentally calls kubectl in another tenant's namespace. How do you prevent this?

---

## Next Step

Stage 4 complete. Move to [stage5/README.md](../stage5/README.md) to start Stage 5 — Fine-tuning.
