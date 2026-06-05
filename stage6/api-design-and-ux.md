---
title: "6B — API Design and UX for LLM Products"
description: Designing interfaces for LLM-powered products — streaming, context management, error handling, and user experience
author: darshan
created: 2026-06-05
tags: [stage-6, llm-app, api-design, ux, streaming, error-handling, product-design]
---

# 6B — API Design and UX for LLM Products

**Module:** stage6/api-design-and-ux.md  
**Goal:** Design APIs and user experiences for LLM-powered products that feel responsive and reliable.  
**Prerequisites:** stage6/llm-application-architecture.md

---

## 1. The LLM UX Challenge

LLM products have unique UX challenges:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM UX CHALLENGES                                           │
│                                                             │
│  1. LATENCY: Generation takes seconds, not milliseconds.  │
│     → Need streaming to feel responsive                     │
│                                                             │
│  2. UNPREDICTABILITY: Same prompt → different outputs.    │
│     → Need graceful error handling and retry logic          │
│                                                             │
│  3. CONTEXT: Users expect the model to "remember".          │
│     → Need session and context management                   │
│                                                             │
│  4. TRANSPARENCY: Users want to understand the output.    │
│     → Need citations, confidence scores, sources           │
│                                                             │
│  5. SAFETY: Models can produce harmful outputs.            │
│     → Need content filtering and safety checks             │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Streaming Responses

Streaming is essential for LLM UX. Users see output as it's generated rather than waiting for the full response.

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import asyncio

app = FastAPI()

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        stream = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": request.prompt}],
            stream=True,
            stream=True
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield f"data: {chunk.choices[0].delta.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream"
    )
```

```javascript
// Client-side handling
const eventSource = new EventSource('/chat/stream', {
    method: 'POST',
    body: JSON.stringify({ prompt: 'What is Kubernetes?' })
});

eventSource.onmessage = (event) => {
    if (event.data === '[DONE]') {
        eventSource.close();
    } else {
        appendToOutput(event.data);
    }
};
```

---

## 3. Server-Sent Events (SSE) Format

SSE is the standard for streaming LLM responses:

```
data: Hello

data:  how

data: are

data: you

data: [DONE]
```

```python
async def sse_format(content: str) -> str:
    """Format content for SSE."""
    # Escape special characters
    escaped = content.replace("\n", "\\n").replace("\r", "\\r")
    return f"data: {escaped}\n\n"

async def generate_sse(request: ChatRequest):
    """Full SSE generation handler."""
    yield "event: connected\n\n"

    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": request.prompt}],
        stream=True
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield await sse_format(chunk.choices[0].delta.content)

    yield "event: done\n\n"
```

---

## 4. Context Management UX

Users expect the model to remember context across turns. Design this explicitly:

```python
class SessionManager:
    """
    Manage conversation context for users.
    """
    def __init__(self, max_history_tokens: int = 8000):
        self.max_history_tokens = max_history_tokens
        self.store = RedisSessionStore()

    def get_context(self, session_id: str) -> list[dict]:
        """
        Get conversation history formatted for the LLM.
        Automatically truncates old messages if context is too long.
        """
        history = self.store.get_history(session_id)

        # Truncate from the beginning if too long
        while self.count_tokens(history) > self.max_history_tokens and len(history) > 2:
            history.pop(0)  # Remove oldest message

        return history

    def add_message(self, session_id: str, role: str, content: str):
        """Add a message to the session."""
        self.store.append(session_id, {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
```

**UX patterns for context:**

| Pattern | When to Use | UX Benefit |
|---------|------------|------------|
| Full history | Short conversations | Seamless memory |
| Summarized history | Long conversations | Maintains context |
| Selective memory | Multi-session products | Relevant context |
| User-controlled | High-stakes applications | User has control |

---

## 5. Error Handling Patterns

LLM APIs fail. Design for this:

```python
class LLMClientWithRetry:
    """
    LLM client with retry logic and fallback.
    """
    def __init__(self, primary_model: str, fallback_model: str):
        self.primary = primary_model
        self.fallback = fallback_model
        self.client = OpenAI()

    def chat_with_fallback(self, messages: list, **kwargs):
        try:
            # Try primary model
            return self.client.chat.completions.create(
                model=self.primary,
                messages=messages,
                **kwargs
            )
        except RateLimitError:
            # Wait and retry
            time.sleep(2)
            return self.client.chat.completions.create(
                model=self.primary,
                messages=messages,
                **kwargs
            )
        except APIError as e:
            # Fallback to backup model
            logger.warning(f"Primary model failed: {e}, falling back")
            return self.client.chat.completions.create(
                model=self.fallback,
                messages=messages,
                **kwargs
            )
```

**Error types and handling:**

| Error | Cause | Handling |
|-------|-------|---------|
| RateLimitError | Too many requests | Retry with backoff |
| InvalidRequestError | Malformed request | Fix request, don't retry |
| APIError | Provider issue | Retry, fallback to backup |
| Timeout | Network issue | Retry |
| ContentFiltered | Safety triggered | Adjust prompt, don't retry |

---

## 6. Progressive Disclosure

LLM products benefit from progressive disclosure — showing details only when needed:

```python
# Simple mode (default)
class SimpleChatUI:
    """Default UI shows just the conversation."""

# Advanced mode (user toggles)
class AdvancedChatUI:
    """Shows token usage, latency, citations."""

    def render_response(self, response: LLMResponse):
        return {
            "answer": response.content,
            "metadata": {
                "tokens_used": response.usage.total_tokens,
                "latency_ms": response.latency_ms,
                "model": response.model,
                "citations": response.citations,
                "confidence": response.confidence
            }
        }
```

**The pattern:**
- Default: Clean, simple interface
- Advanced: Click to reveal token count, model used, sources
- Debug: Full prompt, full response, timing breakdown

---

## 7. Feedback Mechanisms

Allow users to correct the model:

```python
class FeedbackSystem:
    """
    Collect and apply user feedback.
    """
    def submit_feedback(self, response_id: str, feedback: Feedback):
        """
        Store feedback for later analysis.
        """
        self.feedback_store.append({
            "response_id": response_id,
            "user_id": feedback.user_id,
            "rating": feedback.rating,  # thumbs up/down
            "correction": feedback.correction,  # user's suggested fix
            "timestamp": datetime.now().isoformat()
        })

    def get_corrections_for_retraining(self, min_rating: float = 2.0):
        """
        Get high-quality corrections for fine-tuning.
        """
        corrections = self.feedback_store.query(
            min_rating=min_rating,
            has_correction=True
        )
        return [c for c in corrections if c["correction"]]
```

---

## Exercises

### Exercise 1: Streaming Implementation

Implement a streaming endpoint using FastAPI that streams tokens as they're generated. Include proper SSE formatting.

### Exercise 2: Fallback Design

Design a fallback chain for your LLM API: Primary → Fallback 1 → Fallback 2 → Error response. What are the tradeoffs of each fallback?

### Exercise 3: Feedback Loop

How would you design a feedback system that feeds corrections back into your training pipeline?

---

## Next Step

Continue to [ui-patterns.md](./ui-patterns.md) — chat interfaces, copilot patterns, and dashboard integrations.
