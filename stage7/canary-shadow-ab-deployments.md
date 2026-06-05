---
title: "7F — Canary, Shadow, and A/B Deployments"
description: Safe deployment strategies for LLM models — canary releases, shadow mode, A/B testing, and rollback
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, deployment, canary, shadow-mode, ab-testing, rollback, blue-green]
---

# 7F — Canary, Shadow, and A/B Deployments

**Module:** stage7/canary-shadow-ab-deployments.md  
**Goal:** Deploy new model versions safely — with traffic splitting, shadow comparisons, and rollback strategies.  
**Prerequisites:** stage7/model-registries-versioning.md

---

## 1. The Safe Deployment Problem

LLMs have non-deterministic outputs. Traditional blue-green deployment doesn't work — you can't just "check if the response is correct":

```
┌─────────────────────────────────────────────────────────────┐
│ LLM DEPLOYMENT RISKS                                        │
│                                                             │
│  1. QUALITY REGRESSION                                     │
│     New model gives worse answers (hard to detect) │
│                                                             │
│  2. BEHAVIOR DRIFT                                         │
│     Model starts refusing more queries or being too lenient │
│                                                             │
│  3. HALLUCINATION SPIKE                                    │
│     New model makes up facts more often │
│                                                             │
│  4. LATENCY REGRESSION                                     │
│     New model is slower                                    │
│                                                             │
│  You need gradual rollout with measurement, not just switch │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Shadow Mode

Run new model in parallel, compare outputs without serving them to users:

```
┌─────────────────────────────────────────────────────────────┐
│ SHADOW MODE │
│                                                             │
│  User Request → Production Model → Response to user        │
│                  ↓ │
│                  New Model (parallel, no response sent)     │
│                  ↓                                          │
│                  Compare outputs (logged, not sent)         │
│                                                             │
│  User sees production response │
│  Ops team sees: "New model would have returned X" │
│ │
│  Use when: validate quality before any traffic             │
└─────────────────────────────────────────────────────────────┘
```

```python
class ShadowDeployment:
    def __init__(self, production_model, shadow_model):
        self.production = production_model
        self.shadow = shadow_model

    def chat(self, query: str) -> str:
        # Production path (user-facing)
        production_response = self.production.chat(query)

        # Shadow path (comparison only)
        shadow_response = self.shadow.chat(query)

        # Log comparison
        self.log_comparison(query, production_response, shadow_response)

        # Return production response
        return production_response

    def log_comparison(self, query, prod_resp, shadow_resp):
        """
        Log for later analysis:
        - Are responses similar?
        - Does shadow score better on eval?
        - Any concerning differences?
        """
        # Use LLM-as-judge to compare
        comparison = llm_judge_evaluate(query, shadow_resp, prod_resp)
        logger.info("shadow_comparison", {
            "query": query[:100],
            "prod_response": prod_resp[:200],
            "shadow_response": shadow_resp[:200],
            "comparison": comparison
        })
```

---

## 3. Canary Deployment

Route a small percentage of traffic to the new model:

```python
class CanaryRouter:
    def __init__(self, production_model, canary_model, canary_percent: float = 0.05):
        self.production = production_model
        self.canary = canary_model
        self.canary_percent = canary_percent

    def chat(self, query: str, user_id: str) -> str:
        # Consistent hashing — same user always gets same model
        # Prevents user from seeing both models
        bucket = hash(user_id) % 100

        if bucket < self.canary_percent * 100:
            return self.canary.chat(query)
        else:
            return self.production.chat(query)

    def increase_canary(self, new_percent: float):
        """Gradually increase canary traffic."""
        self.canary_percent = new_percent
        logger.info(f"Canary traffic increased to {new_percent * 100}%")
```

```bash
# Kubernetes canary with weighted service
apiVersion: v1
kind: Service
metadata:
  name: llm-service
spec:
  selector:
    app: llm-service
---
# Production deployment (95% weight)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-service-v1
spec:
  replicas: 5
---
# Canary deployment (5% weight)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-service-v2
spec:
  replicas: 1
```

---

## 4. A/B Testing for Models

Test different models or prompts with statistically significant results:

```python
class ABTestManager:
    def __init__(self):
        self.experiments = {}

    def create_experiment(self, name: str, variants: list[dict]):
        """
        variants: [{"name": "gpt-4o", "weight": 0.5},
                    {"name": "llama-70b", "weight": 0.5}]
        """
        self.experiments[name] = {
            "variants": variants,
            "results": {v["name"]: [] for v in variants}
        }

    def get_variant(self, experiment_name: str, user_id: str) -> str:
        """Consistent hashing for A/B test."""
        variants = self.experiments[experiment_name]["variants"]
        bucket = hash(f"{user_id}:{experiment_name}") %100

        cumulative = 0
        for v in variants:
            cumulative += v["weight"] * 100
            if bucket < cumulative:
                return v["name"]

        return variants[0]["name"]

    def record_outcome(self, experiment_name: str, variant: str, metric: str, value: float):
        """Record an outcome metric for a variant."""
        self.experiments[experiment_name]["results"][variant].append({
            "metric": metric,
            "value": value,
            "timestamp": datetime.now().isoformat()
        })

    def analyze(self, experiment_name: str) -> dict:
        """Statistical analysis of A/B test results."""
        import statistics

        results = self.experiments[experiment_name]["results"]
        analysis = {}

        for variant, outcomes in results.items():
            values = [o["value"] for o in outcomes]
            if len(values) >= 30:  # Need enough samples
                analysis[variant] = {
                    "n": len(values),
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values),
                    "95ci":1.96 * statistics.stdev(values) / math.sqrt(len(values))
                }

        return analysis
```

---

## 5. Rollback Strategies

```python
class ModelRollbackManager:
    """
    Manage model rollback with automatic quality gates.
    """
    def __init__(self, registry, eval_suite):
        self.registry = registry
        self.eval_suite = eval_suite
        self.quality_gates = {
            "hallucination_rate_max": 0.05,   # 5% max
            "safety_score_min": 4.0,          # 4.0/5.0 min
            "eval_pass_rate_min": 0.80,        # 80% min
 }

    def deploy_with_gates(self, version: str) -> bool:
        """
        Deploy a model version only if it passes quality gates.
        """
        # Run eval suite
        eval_results = self.eval_suite.run(version)

        # Check each gate
        violations = []
        if eval_results["hallucination_rate"] > self.quality_gates["hallucination_rate_max"]:
            violations.append(f"Hallucination rate {eval_results['hallucination_rate']} exceeds max")

        if eval_results["safety_score"] < self.quality_gates["safety_score_min"]:
            violations.append(f"Safety score {eval_results['safety_score']} below min")

        if eval_results["pass_rate"] < self.quality_gates["eval_pass_rate_min"]:
            violations.append(f"Eval pass rate {eval_results['pass_rate']} below min")

        if violations:
            logger.error(f"Quality gate violations for {version}: {violations}")
            return False

        # All gates passed — promote to production
        self.registry.promote_to_production(version)
        return True

    def auto_rollback_if_degraded(self, current_version: str, window_minutes: int = 15):
        """
        Monitor production metrics and auto-rollback if degraded.
        """
        recent_metrics = self.get_recent_metrics(current_version, window_minutes)

        if recent_metrics["error_rate"] > 0.05:  # 5% error rate
            logger.warning(f"High error rate detected, rolling back {current_version}")
            last_stable = self.registry.get_last_stable_version(current_version)
            self.registry.promote_to_production(last_stable)
            return True

        return False
```

---

## 6. Deployment Decision Tree

```
┌─────────────────────────────────────────────────────────────┐
│ DEPLOYMENT STRATEGY DECISION                                │
│                                                             │
│  Is this a major model change (new base model)?            │
│  │                                                         │
│  ├─ YES → Shadow mode first, then canary 5% → 25% → 100%  │
│  │                                                         │
│  └─ NO (prompt/config change):                            │
│      Is it a small tweak?                                  │
│      ├─ YES → A/B test with fast iteration │
│      └─ NO → Canary10% → observe → full rollout         │
│                                                             │
│  Always have rollback plan before any deployment!         │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Shadow Mode Implementation

Implement shadow mode for a new model version. Log all differences between production and shadow outputs. Run LLM-as-judge on the comparisons after24 hours.

### Exercise 2: Canary with Quality Gates

Build a canary deployment that automatically rolls back if hallucination rate exceeds 5% in a15-minute window.

### Exercise 3: A/B Test Analysis

Design an A/B test to compare two prompts for the same model. What metrics do you track? How many samples do you need for statistical significance?

---

## Next Step

Continue to [autoscaling-high-availability.md](./autoscaling-high-availability.md) — scaling LLM inference deployments for high availability.
