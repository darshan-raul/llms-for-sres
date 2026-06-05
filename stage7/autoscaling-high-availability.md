---
title: "7G — Autoscaling and High Availability"
description: Scaling LLM inference — horizontal pod autoscaling, request queuing, high availability patterns, and failure handling
author: darshan
created: 2026-06-05
tags: [stage-7, mlops, autoscaling, high-availability, kubernetes, hpa, keda, scaling]
---

# 7G — Autoscaling and High Availability

**Module:** stage7/autoscaling-high-availability.md  
**Goal:** Build highly available LLM inference infrastructure that scales with demand.  
**Prerequisites:** stage7/canary-shadow-ab-deployments.md

---

## 1. LLM Autoscaling Is Different

Traditional web app autoscaling: scale on CPU/memory.

LLM autoscaling is harder:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM AUTOSCALING CHALLENGES                                  │
│                                                             │
│  1. GPU RESOURCES — can't scale horizontally on CPU │
│     → Need GPU nodes │
│     → More expensive than CPU-based scaling                │
│                                                             │
│  2. VARIABLE MEMORY PER REQUEST                            │
│     → KV cache grows with sequence length                  │
│     → Hard to predict resource needs │
│                                                             │
│  3. PREFILL/DECODE IMBALANCE                               │
│     → Prefill-heavy requests saturate GPU differently │
│     → Batch composition changes throughput │
│                                                             │
│  4. WARM-UP TIME │
│     → Model loading takes 30-60 seconds                    │
│     → Can't rapidly spin up new instances                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Horizontal Pod Autoscaling (HPA) for vLLM

```yaml
# Kubernetes HPA for vLLM deployment
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: vllm-llama-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-llama-deployment
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
  behavior:
    scaleUp:
      stabilizationWindowSeconds: 60
      policies:
      - type: Percent
        value: 100
        periodSeconds: 15
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Percent
        value: 50
        periodSeconds: 60
```

**Problem:** CPU/memory HPA doesn't capture GPU utilization or request queue depth.

---

## 3. KEDA — Event-Driven Autoscaling

KEDA scales based on queue depth, not just CPU/memory:

```yaml
# KEDA ScaledObject for vLLM based on request queue
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-llama-scaler
spec:
  scaleTargetRef:
    name: vllm-llama-deployment
  minReplicaCount: 1
  maxReplicaCount: 10
  triggers:
  # Scale on number of pending requests in queue
  - type: prometheus
    metadata:
      serverAddress: http://prometheus:9090
      metricName: vllm_pending_requests
      threshold: "10"
      query: sum(vllm_pending_requests{namespace="llm-serving"})
  # Scale on GPU utilization
  - type: prometheus
    metadata:
      serverAddress: http://prometheus:9090
      metricName: gpu_utilization
      threshold: "80"
      query: avg(gpu_utilization{namespace="llm-serving"})
```

---

## 4. Request Queue Management

When traffic exceeds capacity, queue requests instead of dropping them:

```python
import asyncio
from collections import deque
import time

class RequestQueue:
    """
    Token bucket queue with priority and backpressure.
    """
    def __init__(self, max_queue_size: int = 100, timeout: float = 60.0):
        self.max_queue_size = max_queue_size
        self.timeout = timeout
        self.queue = deque()
        self.currently_processing = 0

    async def enqueue(self, request: dict) -> dict:
        """
        Add request to queue. Returns when processed.
        """
        if len(self.queue) >= self.max_queue_size:
            raise QueueFullError(f"Queue has {self.max_queue_size} pending requests")

        request["enqueued_at"] = time.time()
        self.queue.append(request)

        try:
            while request not in self.currently_processing:
                # Check timeout
                wait_time = time.time() - request["enqueued_at"]
                if wait_time > self.timeout:
                    self.queue.remove(request)
                    raise TimeoutError(f"Request timed out after {self.timeout}s")

                await asyncio.sleep(0.1)

 return request["result"]

        finally:
            if request in self.queue:
                self.queue.remove(request)

    def mark_processing(self, request: dict, result: dict):
        """Mark request as done."""
        request["result"] = result
        self.currently_processing.append(request)
```

---

## 5. High Availability Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ HA LLM SERVING ARCHITECTURE                                 │
│                                                             │
│                    ┌─────────────────┐                     │
│                    │ Load Balancer   │                     │
│                    │  (RPS routing)  │                     │
│                    └────────┬────────┘                     │
│                             │                               │
│         ┌───────────────────┼───────────────────┐         │
│         │                   │                   │         │
│  ┌──────▼──────┐    ┌──────▼──────┐    ┌──────▼──────┐   │
│  │  vLLM Pod 1 │ │  vLLM Pod 2 │    │  vLLM Pod 3 │   │
│  │  (GPU 0-1)  │    │  (GPU 2-3)  │    │  (GPU 4-5)  │   │
│  └─────────────┘    └─────────────┘    └─────────────┘   │
│         │                   │                   │         │
│         └───────────────────┼───────────────────┘         │
│                             │                               │
│                    ┌────────▼────────┐                     │
│                    │  Model Artifact │ │
│                    │  (S3/GCS/NFS)   │                     │
│                    └─────────────────┘                     │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# Kubernetes deployment with PodDisruptionBudget
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: vllm-llama-pdb
spec:
  minAvailable: 2  # Always keep 2 pods available during updates
  selector:
    matchLabels:
      app: vllm-llama
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-llama-deployment
spec:
  replicas: 4
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0 # Never go below all replicas
```

---

## 6. Graceful Degradation

When the LLM service is overloaded, degrade gracefully:

```python
class GracefulDegradation:
    """
    Strategies for when LLM capacity is exceeded.
    """
    def __init__(self, llm_client):
        self.llm = llm_client

    async def chat_with_fallback(self, query: str) -> str:
        strategies = [
            # Try primary LLM
            (self.llm.chat, {"timeout": 5.0}),

            # Try smaller/faster model
            (self.llm_small.chat, {"timeout": 3.0}),

            # Return cached response for similar queries
            (self.cache_lookup, {"query": query}),

            # Return placeholder with apology
            (self.fallback_response, {}),
        ]

        for strategy, kwargs in strategies:
            try:
                result = await strategy(**kwargs)
                if result:
                    return result
            except Exception as e:
                logger.warning(f"Strategy {strategy} failed: {e}")
                continue

        return "I'm currently experiencing high demand. Please try again shortly."
```

---

## 7. Scaling Decision Summary

| Scenario | Scaling Strategy |
|----------|-----------------|
| Traffic spike, predictable | Scheduled scaling (cron) + reactive HPA |
| Variable traffic, GPU-heavy | KEDA with queue depth + GPU metrics |
| Global audience, low latency | Multi-region replicas + CDN |
| Cost-sensitive | Scale to zero during off-hours, wake on queue |
| Critical availability | Multi-AZ with min2 replicas, PDB |

---

## Exercises

### Exercise 1: KEDA Setup

Set up KEDA autoscaling for a vLLM deployment based on Prometheus queue depth metrics. Test it by generating load.

### Exercise 2: Graceful Degradation

Build a cascading fallback system: (1) primary model, (2) smaller fallback model, (3) cached response, (4) apology message.

### Exercise 3: HA Architecture

Design a multi-AZ vLLM deployment on Kubernetes. Include PodDisruptionBudget, anti-affinity rules, and a runbook for AZ failure.

---

## Next Step

Stage 7 complete. Move to [stage8/README.md](../stage8/README.md) — MLOps Pipeline & CI/CD.
