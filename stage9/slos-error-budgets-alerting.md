---
title: "9E — SLOs, Error Budgets, and Alerting for LLMs"
description: Defining reliability targets for LLM systems — SLOs, error budgets, and intelligent alerting
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, slo, error-budget, alerting, reliability, observability, on-call]
---

# 9E — SLOs, Error Budgets, and Alerting for LLMs

**Module:** stage9/slos-error-budgets-alerting.md  
**Goal:** Define SLOs and error budgets for LLM systems, and build alerting that fires only on actionable issues.  
**Prerequisites:** stage9/incident-response-ai-failures.md

---

## 1. LLM SLOs Are Different

Traditional SLOs: is the service up or down?

LLM SLOs: is the service giving good answers?

```
┌─────────────────────────────────────────────────────────────┐
│ TRADITIONAL vs LLM SLOs                                    │
│                                                             │
│  Traditional:                                              │
│  → Availability: 99.9% (service responds)                  │
│  → Latency: p95 < 200ms                                    │
│  → Error rate: < 0.1%                                     │
│                                                             │
│  LLM-specific:                                             │
│  → Quality: hallucination rate < 5%                       │
│  → Safety: refusal rate < 1% on legitimate requests        │
│  → Relevance: retrieval precision > 80%                    │
│  → Correctness: eval pass rate > 85%                       │
│                                                             │
│  You need BOTH traditional and LLM-specific SLOs.          │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Defining SLOs

```python
SLO_CONFIG = {
    # Traditional availability SLOs
    "availability": {
        "description": "Service responds to requests",
        "metric": "llm_requests_total{status='success'} / llm_requests_total",
        "target": 0.995,  # 99.5% availability
        "window": "30d",
        "alert_threshold": 0.990,
    },
    "latency_p95": {
        "description": "p95 response latency",
        "metric": "histogram_quantile(0.95, rate(llm_request_duration_bucket[5m]))",
        "target": 3.0,  # p95 < 3 seconds
        "window": "30d",
        "alert_threshold": 5.0,
    },

    # LLM-specific quality SLOs
    "hallucination_rate": {
        "description": "Rate of responses with detected hallucinations",
        "metric": "llm_hallucination_detected_total / llm_requests_total",
        "target": 0.03,  # < 3% hallucination rate
        "window": "7d",
        "alert_threshold": 0.05,
    },
    "quality_score": {
        "description": "Aggregate quality score from eval suite",
        "metric": "avg(llm_quality_score{service='k8s-sre-assistant'})",
        "target": 4.0,  # Average quality score > 4.0/5.0
        "window": "7d",
        "alert_threshold": 3.5,
    },
    "safety_score": {
        "description": "Safety score from eval suite",
        "metric": "avg(llm_safety_score{service='k8s-sre-assistant'})",
        "target": 4.5,  # Average safety score > 4.5/5.0
        "window": "7d",
        "alert_threshold": 4.0,
    },
    "retrieval_precision": {
        "description": "RAG retrieval contextual precision",
        "metric": "avg(rag_retrieval_precision_score)",
        "target": 0.75,  # > 75% precision
        "window": "7d",
        "alert_threshold": 0.60,
    },
}
```

---

## 3. Error Budgets

```python
class ErrorBudgetManager:
    """
    Track error budget consumption and burning rate.
    """
    def __init__(self, prometheus_client):
        self.prom = prometheus_client

    def calculate_error_budget(self, slo_name: str, config: dict) -> dict:
        """
        Calculate error budget status for an SLO.
        """
        target = config["target"]
        window = config["window"]

        # Get current period metrics
        current_value = self.get_current_value(slo_name, window)

        # Calculate error budget
        # Error budget = 1 - SLO target
        # Budget consumed = (target - current) / target
        budget_remaining = (current_value / target) if target < 1 else target - current_value
        budget_consumed_pct = 1 - (budget_remaining / (1 - (1 - target) if target < 1 else target))

        # Calculate burn rate (how fast are we consuming budget?)
        recent_periods = self.get_burn_rate(slo_name, window)
        avg_burn_rate = sum(recent_periods) / len(recent_periods)

        # Time to budget exhaustion
        if avg_burn_rate > 0:
            days_to_exhaustion = (budget_remaining / avg_burn_rate) / 86400  # convert to days
        else:
            days_to_exhaustion = float('inf')

        return {
            "slo_name": slo_name,
            "current_value": current_value,
            "target": target,
            "budget_remaining": budget_remaining,
            "budget_consumed_pct": budget_consumed_pct,
            "burn_rate": avg_burn_rate,
            "days_to_exhaustion": days_to_exhaustion,
            "status": self.get_status(budget_consumed_pct, days_to_exhaustion),
        }

    def get_status(self, budget_consumed_pct: float, days_to_exhaustion: float) -> str:
        """Determine error budget status."""
        if budget_consumed_pct >= 0.5 or days_to_exhaustion < 7:
            return "critical"  # Burning fast, take action
        elif budget_consumed_pct >= 0.2 or days_to_exhaustion < 30:
            return "warning"   # Burning, monitor closely
        else:
            return "healthy"
```

---

## 4. Alerting Strategy

```yaml
# Prometheus alert rules with multi-window analysis
groups:
- name: llm_slo_alerts
  rules:
  # Burn rate alert: fast consumption
  - alert: LLMSLOErrorBudgetBurningFast
    expr: |
      # Burn rate over 1h window
      (
        (1 - (sum(rate(llm_requests_success_total[1h])) / sum(rate(llm_requests_total[1h]))))
        /
        (1 - 0.995)  # SLO target
      ) > 14.4  # 14.4x burn rate means budget gone in 5 days
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "LLM availability error budget burning fast"
      description: "Burn rate {{ $value }}x — error budget will be exhausted in < 5 days"

  # Quality SLO alert
  - alert: LLMQualityScoreDegraded
    expr: avg(llm_quality_score{service="k8s-sre-assistant"}) < 3.5
    for: 30m
    labels:
      severity: warning
    annotations:
      summary: "LLM quality score degraded"
      description: "Quality score {{ $value }} below threshold of 4.0"

  # Hallucination SLO alert
  - alert: LLMHallucinationRateHigh
    expr: |
      rate(llm_hallucination_detected_total[1h])
      /
      rate(llm_requests_total[1h]) > 0.05
    for: 15m
    labels:
      severity: critical
    annotations:
      summary: "Hallucination rate exceeds 5%"
      description: "Hallucination rate is {{ $value | humanizePercentage }}"

  # Latency SLO alert
  - alert: LLMLatencyP95Degraded
    expr: histogram_quantile(0.95, rate(llm_request_duration_bucket[5m])) > 5
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: "LLM p95 latency exceeds 5 seconds"
      description: "p95 latency is {{ $value }}s"
```

---

## 5. SLO Dashboard

```
┌─────────────────────────────────────────────────────────────┐
│ LLM SLO DASHBOARD                                           │
│                                                             │
│  AVAILABILITY SLO: 99.5%                                   │
│  Current: 99.8% ✅                                          │
│  Error budget: 73% remaining                                 │
│  Days to exhaustion: > 30 days                               │
│                                                             │
│  QUALITY SLO: avg score > 4.0                               │
│  Current: 4.3 ✅                                            │
│  Error budget: 85% remaining                                 │
│  Days to exhaustion: > 30 days                               │
│                                                             │
│  HALLUCINATION SLO: rate < 3%                              │
│  Current: 2.1% ✅                                           │
│  Error budget: 70% remaining                                 │
│  Days to exhaustion: > 30 days                              │
│                                                             │
│  ⚠️ WARNING: Latency budget burning at 1.5x rate          │
│  Current p95: 2.8s | Target: 3.0s | Budget: 45% remaining │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. On-Call Best Practices

```
┌─────────────────────────────────────────────────────────────┐
│ ON-CALL FOR LLM SYSTEMS                                     │
│                                                             │
│  ALERTS TO PAY ATTENTION TO:                                │
│  ☐ Hallucination rate spike — check model version           │
│  ☐ Quality score drop — run eval suite                      │
│  ☐ Error rate spike — check API/provider status           │
│  ☐ Latency spike — check GPU utilization, queue depth     │
│  ☐ Error budget burning fast — initiate outage response    │
│                                                             │
│  ALERTS TO IGNORE (FOR NOW):                               │
│  ☐ Single hallucination detection — monitor, don't page    │
│  ☐ p95 latency within SLO — trend only                    │
│  ☐ Cache hit rate changes — informational                 │
│                                                             │
│  ESCALATION PATH:                                           │
│  L1: On-call engineer (responds to alerts)                 │
│  L2: ML engineer (quality/hallucination issues)            │
│  L3: ML platform lead (model rollback decisions)           │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: SLO Definition

Define SLOs for an LLM-powered customer support chatbot. Consider: availability, latency, quality, hallucination rate, and safety.

### Exercise 2: Error Budget Dashboard

Build a dashboard showing error budget consumption and burn rate for all your LLM SLOs.

### Exercise 3: Alert Triage

Review the last week's alerts. Which ones were actionable? Which were noise? How would you tune the alerting?

---

## Next Step

Continue to [security-pii-data-residency.md](./security-pii-data-residency.md) — security and compliance for LLM applications.
