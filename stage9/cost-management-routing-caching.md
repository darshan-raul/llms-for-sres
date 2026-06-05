---
title: "9A — Cost Management (Routing, Caching, Budgets)"
description: Managing LLM costs — token budgeting, semantic caching, model routing, spend alerts, and chargeback
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, cost-management, routing, caching, token-budgeting, chargeback, finops]
---

# 9A — Cost Management (Routing, Caching, Budgets)

**Module:** stage9/cost-management-routing-caching.md  
**Goal:** Control LLM costs systematically — routing, caching, budgets, and chargeback.  
**Prerequisites:** stage8/cicd-for-ai-quality-gates.md

---

## 1. The LLM Cost Problem

LLM costs are invisible until they're not:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM COST SURPRISES                                         │
│                                                             │
│  Prompt: "Explain K8s PDB"                                │
│  Response: 200 tokens × $0.01/1K = $0.002 per request      │
│                                                             │
│  But:                                                      │
│  → Prompt changes → token count changes → cost changes     │
│  → 10K users × 20 req/day × $0.002 = $400/day = $12K/mo │
│                                                             │
│  The real problem:                                          │
│  → Costs are hard to predict                               │
│  → Small prompt changes → big cost changes               │
│  → No visibility into who/what is driving costs           │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Token Budgeting

```python
class TokenBudgetManager:
    """
    Manage token budgets per team/user/application.
    """
    def __init__(self, redis_client):
        self.redis = redis_client

    def check_budget(self, user_id: str, tokens_requested: int) -> tuple[bool, dict]:
        """
        Check if user has budget for this request.
        Returns (allowed, budget_info).
        """
        daily_key = f"budget:daily:{user_id}:{date.today()}"
        monthly_key = f"budget:monthly:{user_id}:{date.today().strftime('%Y-%m')}"

        daily_used = int(self.redis.get(daily_key) or 0)
        monthly_used = int(self.redis.get(monthly_key) or 0)

        daily_limit = self.get_limit(user_id, "daily")
        monthly_limit = self.get_limit(user_id, "monthly")

        daily_remaining = daily_limit - daily_used - tokens_requested
        monthly_remaining = monthly_limit - monthly_used - tokens_requested

        if daily_remaining < 0:
            return False, {
                "reason": "daily_limit_exceeded",
                "daily_used": daily_used,
                "daily_limit": daily_limit,
                "requested": tokens_requested,
            }
        if monthly_remaining < 0:
            return False, {
                "reason": "monthly_limit_exceeded",
                "monthly_used": monthly_used,
                "monthly_limit": monthly_limit,
                "requested": tokens_requested,
            }

        return True, {
            "daily_remaining": daily_remaining,
            "monthly_remaining": monthly_remaining,
        }

    def record_usage(self, user_id: str, tokens_used: int):
        """Record token usage after request."""
        daily_key = f"budget:daily:{user_id}:{date.today()}"
        monthly_key = f"budget:monthly:{user_id}:{date.today().strftime('%Y-%m')}"

        self.redis.incrby(daily_key, tokens_used)
        self.redis.expire(daily_key, 86400 * 2)  # Keep for 2 days

        self.redis.incrby(monthly_key, tokens_used)
        self.redis.expire(monthly_key, 86400 * 35)  # Keep for 35 days
```

---

## 3. Semantic Caching

Cache responses for semantically similar queries:

```python
import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticCache:
    """
    Cache LLM responses using semantic similarity.
    """
    def __init__(self, redis_client, embedder, similarity_threshold: float = 0.95):
        self.redis = redis_client
        self.embedder = embedder
        self.threshold = similarity_threshold

    def get(self, query: str) -> str | None:
        """Get cached response if similar query exists."""
        query_embedding = self.embedder.encode(query)

        # Store query embeddings in redis
        keys = self.redis.keys("cache:embedding:*")
        for key in keys:
            cached_embedding = np.array(json.loads(self.redis.get(key)))
            similarity = cosine_similarity([query_embedding], [cached_embedding])[0][0]

            if similarity >= self.threshold:
                cache_key = key.replace("cache:embedding", "cache:response")
                cached_response = self.redis.get(cache_key)
                if cached_response:
                    return cached_response

        return None

    def set(self, query: str, response: str, ttl: int = 86400):
        """Cache a query-response pair."""
        query_embedding = self.embedder.encode(query)

        # Generate cache key
        cache_key = f"cache:response:{hashlib.md5(query.encode()).hexdigest()}"

        # Store response
        self.redis.setex(cache_key, ttl, response)

        # Store embedding (with same TTL)
        embedding_key = cache_key.replace("cache:response", "cache:embedding")
        self.redis.setex(embedding_key, ttl, json.dumps(query_embedding.tolist()))
```

---

## 4. Model Routing

Route requests to the cheapest model that meets quality requirements:

```python
class ModelRouter:
    """
    Route requests to appropriate model based on task complexity.
    """
    def __init__(self, llm_clients: dict):
        self.clients = llm_clients
        self.routing_rules = {
            "simple_classification": {
                "model": "gpt-4o-mini",
                "max_tokens": 256,
                "estimated_cost_per_1k": 0.00015,
            },
            "extraction": {
                "model": "gpt-4o-mini",
                "max_tokens": 1024,
                "estimated_cost_per_1k": 0.00015,
            },
            "reasoning": {
                "model": "gpt-4o",
                "max_tokens": 2048,
                "estimated_cost_per_1k": 0.005,
            },
            "code_generation": {
                "model": "gpt-4o",
                "max_tokens": 4096,
                "estimated_cost_per_1k": 0.01,
            },
        }

    def route(self, query: str, task_type: str = None) -> str:
        """
        Route to appropriate model for task type.
        """
        if task_type is None:
            task_type = self.classify_task(query)

        rule = self.routing_rules.get(task_type, self.routing_rules["reasoning"])
        return self.clients[rule["model"]].chat(query, max_tokens=rule["max_tokens"])

    def classify_task(self, query: str) -> str:
        """
        Classify task type from query.
        """
        query_lower = query.lower()

        if any(kw in query_lower for kw in ["classify", "categorize", "is this"]):
            return "simple_classification"
        elif any(kw in query_lower for kw in ["extract", "parse", "find all"]):
            return "extraction"
        elif any(kw in query_lower for kw in ["why", "how", "explain", "analyze"]):
            return "reasoning"
        elif any(kw in query_lower for kw in ["write", "generate", "create", "code"]):
            return "code_generation"

        return "reasoning"
```

---

## 5. Cost Monitoring and Alerts

```python
class CostMonitor:
    """
    Monitor LLM costs and alert on anomalies.
    """
    def __init__(self, prometheus_client, alert_manager):
        self.prometheus = prometheus_client
        self.alerts = alert_manager

    def record_request(self, model: str, tokens_used: int, cost: float, user_id: str):
        """Record a request for cost tracking."""
        labels = {"model": model, "user_id": user_id}

        self.prometheus.counter("llm_tokens_total", "Total tokens", ["model"]).inc(tokens_used)
        self.prometheus.counter("llm_cost_total", "Total cost", ["model"]).inc(cost)

    def check_budget_alerts(self):
        """Check if any budgets are approaching/exceeded limits."""
        teams = self.get_team_spend()

        for team_id, spend in teams.items():
            budget = self.get_team_budget(team_id)

            if spend >= budget * 0.9:
                self.alerts.send(
                    to=self.get_team_leads(team_id),
                    message=f"⚠️ {team_id} at 90% of monthly budget: ${spend:.2f}/${budget:.2f}"
                )

            if spend >= budget:
                self.alerts.send(
                    to=self.get_team_leads(team_id),
                    severity="critical",
                    message=f"🚨 {team_id} has exceeded monthly budget: ${spend:.2f}/${budget:.2f}"
                )

    def generate_cost_report(self, team_id: str = None) -> dict:
        """Generate cost breakdown report."""
        return {
            "period": "monthly",
            "total_cost": self.calculate_total_cost(team_id),
            "by_model": self.breakdown_by_model(team_id),
            "by_user": self.breakdown_by_user(team_id),
            "trend": self.calculate_trend(team_id),
        }
```

---

## 6. Chargeback Reporting

```python
def generate_chargeback_report(month: str) -> dict:
    """
    Generate chargeback report by team.
    """
    costs = query("""
        SELECT
            team_id,
            SUM(tokens_used * price_per_token) as total_cost,
            SUM(tokens_used) as total_tokens,
            COUNT(*) as request_count
        FROM llm_requests
        WHERE month = ?
        GROUP BY team_id
        ORDER BY total_cost DESC
    """, [month])

    return {
        "month": month,
        "total_cost": sum(c["total_cost"] for c in costs),
        "by_team": [
            {
                "team": c["team_id"],
                "cost": c["total_cost"],
                "tokens": c["total_tokens"],
                "requests": c["request_count"],
                "cost_share_pct": c["total_cost"] / sum(c["total_cost"] for c in costs) * 100,
            }
            for c in costs
        ]
    }
```

---

## Exercises

### Exercise 1: Semantic Cache

Build a semantic cache that stores responses and retrieves them for queries with > 95% similarity. Measure cache hit rate on your request logs.

### Exercise 2: Cost Dashboard

Build a cost dashboard showing: (1) daily/weekly/monthly spend, (2) breakdown by model, (3) breakdown by team, (4) cost per user.

### Exercise 3: Budget Alerts

Set up budget alerts that notify teams when they're at 50%, 80%, and 100% of their monthly budget.

---

## Next Step

Continue to [multi-tenant-isolation-quotas.md](./multi-tenant-isolation-quotas.md) — isolating tenants and enforcing quotas in multi-user LLM systems.
