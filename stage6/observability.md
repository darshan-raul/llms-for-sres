---
title: "6G — Observability for LLM Applications"
description: Logging, tracing, metrics, and debugging — building observability for LLM applications
author: darshan
created: 2026-06-05
tags: [stage-6, llm-app, observability, logging, tracing, metrics, openTelemetry, debugging]
---

# 6G — Observability for LLM Applications

**Module:** stage6/observability.md  
**Goal:** Build production observability for LLM applications — tracing, metrics, logging, and debugging.  
**Prerequisites:** stage6/safety-and-red-teaming.md

---

## 1. Why LLM Observability Is Different

Traditional software: deterministic inputs → deterministic outputs  
LLM applications: inputs + model → non-deterministic outputs

```
┌─────────────────────────────────────────────────────────────┐
│ TRADITIONAL vs LLM OBSERVABILITY                           │
│                                                             │
│  Traditional:                                              │
│  → Exact inputs known                                      │
│  → Exact outputs known                                     │
│  → Debugging: "why did X happen?" → check logs            │
│                                                             │
│  LLM Applications:                                         │
│  → Same input → different outputs                         │
│  → Outputs are high-dimensional (free text)                │
│  → Debugging: "why did the model say that?"                │
│  → Need: full prompt/response trace, token-level detail   │
└─────────────────────────────────────────────────────────────┘
```

You need to see: the full prompt chain, retrieved context, model output, and timing at every step.

---

## 2. The LLM Observability Stack

```
┌─────────────────────────────────────────────────────────────┐
│ LLM OBSERVABILITY STACK                                    │
│                                                             │
│  TRACES: Full request lifecycle                             │
│  → Every LLM call with input/output                        │
│  → Every tool call with arguments and results             │
│  → Every retrieval with query and results                 │
│                                                             │
│  METRICS: Aggregated health                                 │
│  → Request rate, error rate, latency                       │
│  → Token usage, cost                                       │
│  → Quality scores, user feedback                           │
│                                                             │
│  LOGS: Detailed events                                      │
│  → Structured request/response logs                        │
│  → Errors, warnings                                        │
│  → Audit trail                                            │
│                                                             │
│  EVALS: Quality measurement                                 │
│  → Automated quality scores                                │
│  → Drift detection                                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Distributed Tracing with OpenTelemetry

Trace every LLM call end-to-end:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace import OTLPSpanExporter
from opentelemetry.trace import Status, StatusCode

# Setup
trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://jaeger:4317"))
)
tracer = trace.get_tracer(__name__)

# Instrumented LLM client
class TracedLLMClient:
    def __init__(self, client):
        self.client = client
        self.tracer = trace.get_tracer(__name__)

    def chat(self, messages: list, model: str = "gpt-4o", **kwargs):
        with self.tracer.start_as_current_span("llm.chat") as span:
            span.set_attribute("llm.model", model)
            span.set_attribute("llm.messages_count", len(messages))

            try:
                start = time.time()
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    **kwargs
                )
                duration = time.time() - start

                span.set_attribute("llm.tokens_used", response.usage.total_tokens)
                span.set_attribute("llm.prompt_tokens", response.usage.prompt_tokens)
                span.set_attribute("llm.completion_tokens", response.usage.completion_tokens)
                span.set_attribute("llm.duration_ms", duration * 1000)
                span.set_attribute("llm.response_id", response.id)

                span.set_status(Status(StatusCode.OK))
                return response

            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
                raise
```

---

## 4. Tracing RAG Pipelines

Trace the full RAG pipeline:

```python
@tracer.start_as_current_span("rag.pipeline")
def traced_rag_pipeline(query: str, user_id: str):
    span = trace.get_current_span()
    span.set_attribute("user_id", user_id)
    span.set_attribute("query_length", len(query))

    # Retrieval span
    with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
        retrieve_start = time.time()
        docs = vector_db.query(
            embed(query),
            top_k=10,
            filter={"user_id": user_id}
        )
        retrieve_span.set_attribute("retrieved_doc_count", len(docs))
        retrieve_span.set_attribute("retrieve_duration_ms", (time.time() - retrieve_start) * 1000)

    # Context building span
    with tracer.start_as_current_span("rag.build_context") as context_span:
        context = build_context(docs)
        context_span.set_attribute("context_tokens", estimate_tokens(context))

    # Generation span
    with tracer.start_as_current_span("llm.generate") as gen_span:
        gen_start = time.time()
        response = llm_client.chat(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context: {context}\n\nQuery: {query}"}
            ]
        )
        gen_span.set_attribute("llm.duration_ms", (time.time() - gen_start) * 1000)
        gen_span.set_attribute("llm.tokens_used", response.usage.total_tokens)

    return response
```

---

## 5. Key Metrics

```python
# Prometheus metrics for LLM applications
from prometheus_client import Counter, Histogram, Gauge

# Request metrics
llm_requests_total = Counter(
    "llm_requests_total",
    "Total LLM requests",
    ["model", "status"]
)

llm_request_duration = Histogram(
    "llm_request_duration_seconds",
    "LLM request duration",
    ["model"],
    buckets=[0.1, 0.5, 1, 2, 5, 10]
)

# Token metrics
llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total tokens used",
    ["model", "type"]  # type = prompt | completion
)

# Cost metrics
llm_cost_total = Counter(
    "llm_cost_total_dollars",
    "Total estimated LLM cost",
    ["model"]
)

# Quality metrics
user_feedback_score = Histogram(
    "user_feedback_score",
    "User feedback scores",
    buckets=[1, 2, 3, 4, 5]
)

# RAG metrics
rag_retrieval_precision = Gauge(
    "rag_retrieval_precision",
    "Estimated retrieval precision",
    ["retriever"]
)

# Instrument your application
@app.middleware("http")
async def metrics_middleware(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    llm_requests_total.labels(
        model=get_model_from_request(request),
        status=response.status_code
    ).inc()

    llm_request_duration.labels(
        model=get_model_from_request(request)
    ).observe(duration)

    return response
```

---

## 6. Structured Logging

Log full request/response for debugging:

```python
import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ]
)

logger = structlog.get_logger()

def log_llm_request(request_id: str, messages: list, response: dict, duration_ms: float):
    """
    Log a complete LLM request/response for debugging.
    """
    logger.info(
        "llm_request",
        request_id=request_id,
        model=response.get("model"),
        message_count=len(messages),
        prompt_tokens=response.get("usage", {}).get("prompt_tokens"),
        completion_tokens=response.get("usage", {}).get("completion_tokens"),
        total_tokens=response.get("usage", {}).get("total_tokens"),
        duration_ms=duration_ms,
        # Don't log full message content in production (PII/cost)
        # Only log metadata
    )

def log_llm_error(request_id: str, error: Exception, context: dict):
    """
    Log errors with full context for debugging.
    """
    logger.error(
        "llm_error",
        request_id=request_id,
        error_type=type(error).__name__,
        error_message=str(error),
        context=context,
        # Include full prompt for debugging (strip PII in production)
        prompt_length=context.get("prompt_length", 0),
    )
```

---

## 7. Alerting on LLM Application Metrics

```python
# Alert rules (Prometheus AlertManager)

ALERT_RULES = [
    {
        "name": "HighErrorRate",
        "condition": "rate(llm_requests_total{status='error'}[5m]) / rate(llm_requests_total[5m]) > 0.05",
        "severity": "critical",
        "description": "LLM error rate > 5%"
    },
    {
        "name": "HighLatency",
        "condition": "histogram_quantile(0.95, rate(llm_request_duration_seconds_bucket[5m])) > 10",
        "severity": "warning",
        "description": "LLM p95 latency > 10s"
    },
    {
        "name": "HighCostRate",
        "condition": "rate(llm_cost_total_dollars[1h]) > 100",
        "severity": "warning",
        "description": "LLM cost rate > $100/hour"
    },
    {
        "name": "LowQualityScore",
        "condition": "user_feedback_score_sum / user_feedback_score_count < 3.0",
        "severity": "warning",
        "description": "User feedback score < 3.0"
    },
    {
        "name": "RetrievalQualityDegradation",
        "condition": "rag_retrieval_precision < 0.6",
        "severity": "warning",
        "description": "RAG retrieval precision below threshold"
    }
]
```

---

## 8. Debugging Production Issues

Common production issues and how to diagnose them:

| Issue | Symptoms | Diagnosis | Fix |
|-------|----------|-----------|-----|
| Model outputting bad responses | User complaints | Check prompt, retrieved context | Update prompt template, filter retrieved docs |
| High latency | Slow response times | Check trace for bottleneck | Optimize retrieval, add caching |
| High error rate | API errors | Check logs for error types | Add retry logic, fallback model |
| Cost spike | Unexpected charges | Check token usage per request | Add rate limiting, optimize prompts |
| Hallucinations | Factual errors | Trace retrieved context | Improve retrieval, add citations |

---

## Exercises

### Exercise 1: Trace Instrumentation

Instrument a RAG pipeline with OpenTelemetry spans. Identify where you'd put spans for: retrieval, context building, generation.

### Exercise 2: Alert Design

Design alerts for a production LLM application. What are your SLOs and what alerts would fire if you breach them?

### Exercise 3: Cost Attribution

How would you attribute LLM costs to individual users or teams for chargeback?

---

## Next Step

Continue to [building-an-end-to-end-project.md](./building-an-end-to-end-project.md) — putting it all together in a complete LLM-powered application.
