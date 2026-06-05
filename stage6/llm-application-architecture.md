---
title: "6A — LLM Application Architecture"
description: Patterns for structuring LLM applications — from simple API wrappers to complex multi-tier systems
author: darshan
created: 2026-06-05
tags: [stage-6, llm-app, architecture, patterns, system-design, api-gateway]
---

# 6A — LLM Application Architecture

**Module:** stage6/llm-application-architecture.md  
**Goal:** Design production-grade LLM applications — architecture patterns, component separation, and scaling considerations.  
**Prerequisites:** stage4/agentic-ai.md, stage5/production-deployment.md

---

## 1. The LLM Application Stack

A production LLM application has layers:

```
┌─────────────────────────────────────────────────────────────┐
│                   LLM APPLICATION STACK                    │
│                                                             │
│  Layer 5: USER INTERFACE                                   │
│            Web app, API, Slack bot, CLI                     │
│                                                             │
│  Layer 4: APPLICATION LOGIC                                │
│            Routing, session management, business rules      │
│                                                             │
│  Layer 3: LLM ORCHESTRATION                               │
│            Prompt management, chaining, tools, memory        │
│                                                             │
│  Layer 2: RETRIEVAL / TOOLS                                │
│            RAG pipeline, function calls, external APIs     │
│                                                             │
│  Layer 1: LLM INFERENCE                                    │
│            API calls, model serving, caching                 │
└─────────────────────────────────────────────────────────────┘
```

Each layer has different concerns. Separating them makes each easier to test, scale, and debug independently.

---

## 2. Simple API Wrapper Pattern

For straightforward single-purpose applications:

```python
# Simple single-file LLM application
# Good for: prototypes, internal tools, simple workflows

from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
client = OpenAI()

class Request(BaseModel):
    prompt: str
    system: str = "You are a helpful assistant."

class Response(BaseModel):
    answer: str
    tokens_used: int

@app.post("/chat", response_model=Response)
def chat(req: Request):
    result = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": req.system},
            {"role": "user", "content": req.prompt}
        ]
    )
    return Response(
        answer=result.choices[0].message.content,
        tokens_used=result.usage.total_tokens
    )
```

**When to use:** Prototypes, simple chatbots, internal tools. Not for production with multiple features.

---

## 3. Layered Architecture Pattern

For production applications with multiple features:

```python
# layered_architecture/
# ├── routers/          # API endpoints
# ├── services/          # Business logic
# ├── llm/              # LLM orchestration
# ├── retrieval/        # RAG and search
# ├── tools/            # Tool definitions
# └── models/           # Data models

# routers/chat.py
class ChatService:
    def __init__(self, llm: LLMOrchestrator, retrieval: RetrievalService):
        self.llm = llm
        self.retrieval = retrieval

    def chat(self, query: str, user_id: str, session_id: str) -> ChatResponse:
        # Get session context
        session = self.session_store.get(session_id)

        # Retrieve relevant context
        context = self.retrieval.retrieve(query, user_id=user_id)

        # Build prompt
        prompt = self.prompt_builder.build(
            query=query,
            context=context,
            session=session
        )

        # Generate response
        response = self.llm.generate(prompt, system=SYSTEM_PROMPT)

        # Store in session
        self.session_store.append(session_id, query, response)

        return ChatResponse(response=response, session_id=session_id)
```

**Each layer is independently testable:**
- Unit test the prompt builder
- Integration test the retrieval layer
- E2E test the full service

---

## 4. Agent-Based Architecture Pattern

For complex, multi-step applications:

```python
class AgentApplication:
    """
    Full agent-based application architecture.
    """
    def __init__(self):
        # Core components
        self.llm = LLMOrchestrator()
        self.tools = ToolRegistry()
        self.memory = MemorySystem()
        self.session = SessionManager()

        # Register tools
        self.tools.register(kubectl_tools)
        self.tools.register(aws_tools)
        self.tools.register(slack_tools)

        # Configure agent
        self.agent = Agent(
            llm=self.llm,
            tools=self.tools,
            memory=self.memory,
            session=self.session,
            autonomy_level=AutonomyLevel.APPROVE
        )

    def handle_request(self, request: Request) -> Response:
        # Route to appropriate handler
        if request.type == "chat":
            return self.handle_chat(request)
        elif request.type == "incident":
            return self.handle_incident(request)
        elif request.type == "command":
            return self.handle_command(request)

    def handle_incident(self, request: Request) -> Response:
        # Run the incident response agent
        result = self.agent.run(
            goal=f"Investigate and respond to incident: {request.incident_id}",
            context=request.incident_data
        )
        return Response(status="completed", result=result)
```

---

## 5. API Gateway Pattern

For multi-tenant or multi-model applications:

```python
class LLMGateway:
    """
    API gateway that routes requests to appropriate models/agents.
    """
    def __init__(self):
        self.routing_table = {
            "simple-chat": {
                "model": "gpt-4o-mini",
                "max_tokens": 2048,
                "cache": True
            },
            "complex-reasoning": {
                "model": "gpt-4o",
                "max_tokens": 4096,
                "cache": False
            },
            "kubernetes-ops": {
                "agent": "k8s-agent",
                "autonomy": "approve",
                "cache": False
            }
        }

    async def route(self, request: Request) -> Response:
        route = self.routing_table.get(request.intent, self.routing_table["simple-chat"])

        # Rate limiting per tenant
        if not self.rate_limiter.check(request.tenant_id):
            raise RateLimitExceeded()

        # Check cache
        if route.get("cache"):
            cached = self.cache.get(request)
            if cached:
                return cached

        # Route to appropriate handler
        if "agent" in route:
            result = await self.agent_pool.run(route["agent"], request)
        else:
            result = await self.llm_client.chat(request, **route)

        # Cache if enabled
        if route.get("cache"):
            self.cache.set(request, result)

        return result
```

---

## 6. Microservices vs Monolith for LLM Apps

| Factor | Monolith | Microservices |
|--------|----------|---------------|
| Complexity | Low | High |
| Deployment | Simple | Complex |
| Scaling | Scale entire app | Scale individual components |
| Latency | Lower (no network) | Higher (network hops) |
| Debugging | Easier | Harder |
| Best For | <100 req/min | >1000 req/min, multiple teams |

**For most LLM applications:** Start with a monolith. Extract services only when you have clear scaling or team separation needs.

---

## 7. Component Responsibilities

```
┌─────────────────────────────────────────────────────────────┐
│                  COMPONENT RESPONSIBILITIES                 │
│                                                             │
│  API Gateway        → Auth, rate limiting, routing          │
│  Session Manager    → Conversation history, state           │
│  Prompt Manager     → Versioning, A/B testing, templates   │
│  Retrieval Service  → RAG, search, context retrieval       │
│  Tool Registry      → Tool definitions, access control     │
│  LLM Orchestrator   → Model calls, caching, fallbacks      │
│  Memory System      → Long-term knowledge, user preferences │
│  Evaluation Service → Quality metrics, user feedback        │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Pattern Selection

For each use case, which architecture pattern fits?

1. Internal chatbot used by 10 people.
2. Multi-tenant customer support AI.
3. Autonomous Kubernetes incident responder.

### Exercise 2: Component Isolation

Your monolith application is slowing down because the RAG retrieval is blocking the LLM call. How do you diagnose and fix this?

### Exercise 3: Scaling Decision

Your LLM application is hitting rate limits on the external API. What are your options?

---

## Next Step

Continue to [api-design-and-ux.md](./api-design-and-ux.md) — designing interfaces for LLM-powered products.
