---
title: "9C — Observability Stack for LLM Systems"
description: Building a complete observability stack for LLM systems — traces, metrics, logs, and AI-specific dashboards
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, observability, openTelemetry, prometheus, grafana, dashboards, tracing]
---

# 9C — Observability Stack for LLM Systems

**Module:** stage9/observability-stack-llm.md  
**Goal:** Build a complete observability stack for LLM systems — collection, storage, and visualization.  
**Prerequisites:** stage9/multi-tenant-isolation-quotas.md

---

## 1. The LLM Observability Stack

```
┌─────────────────────────────────────────────────────────────┐
│ LLM OBSERVABILITY LAYERS                                    │
│                                                             │
│  COLLECTION:                                                │
│  OpenTelemetry SDK → auto-instrument LLM calls            │
│                                                             │
│  STORAGE:                                                   │
│  Traces → Jaeger / Tempo (Grafana)                       │
│  Metrics → Prometheus / CloudWatch                        │
│  Logs → Loki / ELK                                        │
│                                                             │
│  VISUALIZATION:                                             │
│  Dashboards → Grafana                                      │
│  Alerting → AlertManager / PagerDuty                       │
│                                                             │
│  AI-SPECIFIC:                                               │
│  LangSmith / Weights & Biases / Phoenix                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. OpenTelemetry for LLMs

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

# Configure resource with AI-specific attributes
resource = Resource.create({
    "service.name": "k8s-sre-assistant",
    "deployment.environment": "production",
    "ai.model.name": "gpt-4o",
    "ai.model.version": "2024-06",
})

trace.set_tracer_provider(TracerProvider(resource=resource))
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://tempo:4317"))
)
tracer = trace.get_tracer(__name__)

# Instrument LLM calls with AI-specific attributes
@tracer.start_as_current_span("llm.chat")
def traced_llm_call(messages: list, model: str = "gpt-4o", **kwargs):
    span = trace.get_current_span()

    span.set_attribute("ai.model.name", model)
    span.set_attribute("ai.messages.count", len(messages))
    span.set_attribute("ai.request.id", generate_request_id())

    # Count tokens in messages
    total_input_tokens = sum(count_tokens(m["content"]) for m in messages)
    span.set_attribute("ai.tokens.input", total_input_tokens)

    start_time = time.time()
    try:
        response = openai.chat.completions.create(
            model=model,
            messages=messages,
            **kwargs
        )
        duration = time.time() - start_time

        span.set_attribute("ai.tokens.output", response.usage.completion_tokens)
        span.set_attribute("ai.tokens.total", response.usage.total_tokens)
        span.set_attribute("ai.duration_ms", duration * 1000)
        span.set_attribute("ai.response.id", response.id)
        span.set_attribute("ai.latency.first_token_ms", response.latency_first_token)

        # Record cost
        cost = calculate_cost(model, response.usage.total_tokens)
        span.set_attribute("ai.cost.dollars", cost)

        span.set_status(trace.Status(trace.StatusCode.OK))
        return response

    except Exception as e:
        span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
        span.record_exception(e)
        raise
```

---

## 3. Key Metrics

```python
# Prometheus metrics for LLM systems
from prometheus_client import Counter, Histogram, Gauge

# Request metrics
llm_requests_total = Counter(
    "llm_requests_total",
    "Total LLM requests",
    ["model", "status", "tenant_id"]
)

llm_request_duration = Histogram(
    "llm_request_duration_seconds",
    "LLM request duration by phase",
    ["model", "phase"],  # phase: prefill, decode, total
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

# Token metrics
llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total tokens by type",
    ["model", "type"]  # type: input, output
)

# Cost metrics
llm_cost_dollars = Counter(
    "llm_cost_dollars",
    "Total cost in dollars",
    ["model", "tenant_id"]
)

# Quality metrics
llm_quality_score = Gauge(
    "llm_quality_score",
    "LLM quality score (from eval)",
    ["model", "metric"]  # metric: hallucination, safety, relevance
)

# Cache metrics
llm_cache_hit_total = Counter(
    "llm_cache_hit_total",
    "Total cache hits",
    ["cache_type"]  # cache_type: semantic, exact
)

# RAG metrics
rag_retrieval_precision = Gauge(
    "rag_retrieval_precision_score",
    "RAG retrieval precision",
    ["retriever"]
)
```

---

## 4. Grafana Dashboard

```json
{
  "dashboard": {
    "title": "LLM System Overview",
    "panels": [
      {
        "title": "Request Rate",
        "type": "timeseries",
        "targets": [
          {
            "expr": "rate(llm_requests_total[5m])",
            "legendFormat": "{{model}} - {{status}}"
          }
        ]
      },
      {
        "title": "Token Usage",
        "type": "timeseries",
        "targets": [
          {
            "expr": "rate(llm_tokens_total[1h])",
            "legendFormat": "{{model}} - {{type}}"
          }
        ]
      },
      {
        "title": "Cost per Hour",
        "type": "stat",
        "targets": [
          {
            "expr": "rate(llm_cost_dollars[1h]) * 3600",
            "legendFormat": "{{model}}"
          }
        ]
      },
      {
        "title": "Latency p50/p95/p99",
        "type": "timeseries",
        "targets": [
          {
            "expr": "histogram_quantile(0.50, rate(llm_request_duration_bucket[5m]))",
            "legendFormat": "p50"
          },
          {
            "expr": "histogram_quantile(0.95, rate(llm_request_duration_bucket[5m]))",
            "legendFormat": "p95"
          },
          {
            "expr": "histogram_quantile(0.99, rate(llm_request_duration_bucket[5m]))",
            "legendFormat": "p99"
          }
        ]
      },
      {
        "title": "Quality Scores",
        "type": "gauge",
        "targets": [
          {
            "expr": "llm_quality_score{model=\"gpt-4o\", metric=\"safety\"}",
            "legendFormat": "Safety"
          },
          {
            "expr": "llm_quality_score{model=\"gpt-4o\", metric=\"relevance\"}",
            "legendFormat": "Relevance"
          }
        ]
      },
      {
        "title": "Cache Hit Rate",
        "type": "stat",
        "targets": [
          {
            "expr": "sum(rate(llm_cache_hit_total[5m])) / sum(rate(llm_requests_total[5m]))",
            "legendFormat": "Cache Hit Rate"
          }
        ]
      }
    ]
  }
}
```

---

## 5. Tracing RAG Pipelines

```python
from opentelemetry import trace

@tracer.start_as_current_span("rag.pipeline")
async def traced_rag_pipeline(query: str, tenant_id: str):
    span = trace.get_current_span()
    span.set_attribute("tenant_id", tenant_id)
    span.set_attribute("query.length", len(query))

    # Embedding span
    with tracer.start_as_current_span("rag.embed") as embed_span:
        embed_start = time.time()
        query_embedding = embed_model.encode(query)
        embed_span.set_attribute("embedding.duration_ms", (time.time() - embed_start) * 1000)
        embed_span.set_attribute("embedding.dimensions", len(query_embedding))

    # Retrieval span
    with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
        retrieve_start = time.time()
        docs = vector_db.query(
            query_embedding,
            filter={"tenant_id": tenant_id},
            top_k=10
        )
        retrieve_span.set_attribute("retrieved.doc_count", len(docs))
        retrieve_span.set_attribute("retrieved.duration_ms", (time.time() - retrieve_start) * 1000)

        if docs:
            avg_score = sum(d.score for d in docs) / len(docs)
            retrieve_span.set_attribute("retrieved.avg_relevance_score", avg_score)

    # Context building span
    with tracer.start_as_current_span("rag.build_context") as context_span:
        context = build_context(docs)
        context_span.set_attribute("context.tokens", count_tokens(context))

    # Generation span
    with tracer.start_as_current_span("llm.generate") as gen_span:
        gen_start = time.time()
        response = llm_client.chat(messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context: {context}\n\nQuery: {query}"}
        ])
        gen_span.set_attribute("gen.duration_ms", (time.time() - gen_start) * 1000)
        gen_span.set_attribute("gen.tokens_used", response.usage.total_tokens)

    return response
```

---

## 6. Alert Rules

```yaml
# Prometheus alerting rules for LLM systems
groups:
- name: llm_alerts
  rules:
  - alert: HighErrorRate
    expr: rate(llm_requests_total{status="error"}[5m]) / rate(llm_requests_total[5m]) > 0.05
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "LLM error rate above 5%"

  - alert: HighLatency
    expr: histogram_quantile(0.95, rate(llm_request_duration_bucket[5m])) > 5
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: "LLM p95 latency above 5 seconds"

  - alert: BudgetAt90Percent
    expr: llm_cost_dollars_total / llm_budget_monthly > 0.9
    for: 1h
    labels:
      severity: warning
    annotations:
      summary: "LLM budget at 90% for the month"

  - alert: QualityDegradation
    expr: llm_quality_score < 3.5
    for: 30m
    labels:
      severity: critical
    annotations:
      summary: "LLM quality score dropped below threshold"

  - alert: LowCacheHitRate
    expr: rate(llm_cache_hit_total[1h]) / rate(llm_requests_total[1h]) < 0.1
    for: 2h
    labels:
      severity: info
    annotations:
      summary: "Cache hit rate below 10%, consider increasing cache size"
```

---

## Exercises

### Exercise 1: OTel Instrumentation

Instrument a full RAG pipeline with OpenTelemetry spans. Include spans for embedding, retrieval, context building, and generation.

### Exercise 2: Grafana Dashboard

Build a Grafana dashboard for an LLM application with: (1) request rate, (2) latency percentiles, (3) token usage, (4) cost, (5) quality scores.

### Exercise 3: Alert Rules

Write Prometheus alerting rules for: (1) high error rate, (2) latency regression, (3) quality degradation, (4) budget threshold.

---

## Next Step

Continue to [incident-response-ai-failures.md](./incident-response-ai-failures.md) — incident response procedures specific to AI/LLM failures.
