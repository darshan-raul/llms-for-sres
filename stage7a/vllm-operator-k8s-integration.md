---
title: "7A-6 — vLLM Operator and Kubernetes Integration"
description: Deploying vLLM on Kubernetes with the vLLM Operator — custom resources, auto-scaling, and GitOps-style deployments for LLM inference
author: darshan
created: 2026-06-05
tags: [stage-7a, vllm, kubernetes, operator, k8s, autoscaling, custom-resource, vllm-operator]
---

# 7A-6 — vLLM Operator and Kubernetes Integration

**Module:** stage7a/vllm-operator-k8s-integration.md  
**Goal:** Deploy and manage vLLM on Kubernetes using the vLLM Operator — custom resources, HPA, KEDA, and GitOps-style deployment patterns.  
**Prerequisites:** stage7a/vllm-multi-node-distributed.md, stage7b/vllm-on-kubernetes.md

---

## 1. The vLLM Operator

The vLLM Operator extends Kubernetes with a `VLLMPermission` custom resource definition (CRD) for declarative vLLM deployment management.

```yaml
# vllm-deployment.yaml — the VLLM CRD
apiVersion: vllm.ai/v1
kind: VLLMPermission
metadata:
  name: llama-2-70b
  namespace: llm-serving
spec:
  model: meta-llama/Llama-2-70b-hf
  image: vllm/vllm-openai:latest
  replicas: 2
  tensorParallelSize: 4
  pipelineParallelSize: 1
  gpuMemoryUtilization: 0.85
  maxModelLen: 8192
  healthPort: 8000
  ports:
    - name: http
      containerPort: 8000
  resources:
    gpu: "4"
    memory: "32Gi"
  nodeSelector:
    gpu: nvidia
  tolerations:
    - key: "nvidia.com/gpu"
      operator: "Exists"
      effect: "NoSchedule"
---
apiVersion: v1
kind: Service
metadata:
  name: llama-2-70b
  namespace: llm-serving
spec:
  type: ClusterIP
  selector:
    app: llama-2-70b
  ports:
    - name: http
      port: 8000
```

```bash
# Install the vLLM Operator
kubectl apply -f https://raw.githubusercontent.com/vllm-project/vllm/main/operator/crds/vllm.ai_vllmpermissions.yaml

# Deploy the model
kubectl apply -f vllm-deployment.yaml

# Check status
kubectl get vllmp -n llm-serving
kubectl describe vllmp llama-2-70b -n llm-serving
```

---

## 2. VLLMPermission CRD Deep Dive

```yaml
# Full VLLMPermission spec reference
apiVersion: vllm.ai/v1
kind: VLLMPermission
metadata:
  name: my-model
  namespace: llm-serving
spec:
  # Model configuration
  model: meta-llama/Llama-2-7b-hf          # Required: model name or HuggingFace path
  hfAuthSecret: hf-token-secret            # Optional: HF token for gated models

  # Scaling configuration
  replicas: 2                               # Number of replicas
  tensorParallelSize: 2                      # TP per replica
  pipelineParallelSize: 1                    # PP per replica
  gpuMemoryUtilization: 0.85               # KV cache fraction (0.0-1.0)

  # Serving configuration
  maxModelLen: 8192                         # Max context length
  maxNumBatchedTokens: 8192                 # Max tokens per forward pass
  maxNumSeqs: 256                           # Max concurrent sequences
  enableChunkedPrefill: true                # Chunked prefill enable

  # Container configuration
  image: vllm/vllm-openai:latest           # vLLM image
  imagePullPolicy: IfNotPresent
  ports:
    - name: http
      containerPort: 8000
  healthPort: 8001                          # Health check port
  readinessProbe:
    httpGet:
      path: /health
      port: 8001
    initialDelaySeconds: 30
    periodSeconds: 10

  # Resource requests
  resources:
    gpu: "2"                                # GPUs per replica
    memory: "64Gi"

  # Pod scheduling
  nodeSelector:
    gpu.vendor: nvidia
  tolerations:
    - key: "nvidia.com/gpu"
      operator: "Exists"
      effect: "NoSchedule"
  affinity:
    podAntiAffinity:
      preferredDuringSchedulingIgnoredDuringExecution:
        - weight: 100
          podAffinityTerm:
            labelSelector:
              matchLabels:
                app: my-model

  # Autoscaling
  autoscaling:
    enabled: true
    minReplicas: 1
    maxReplicas: 10
    targetGPUUtilization: 75
```

---

## 3. Auto-Scaling with KEDA

KEDA (Kubernetes Event-Driven Autoscaling) scales based on queue depth — when the request queue grows, KEDA scales replicas up.

```yaml
# keda-scaled-object.yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-scaler
  namespace: llm-serving
spec:
  scaleTargetRef:
    name: llama-2-70b  # References the Deployment, not the VLLMPermission
  pollingInterval: 5      # Check queue every 5 seconds
  cooldownPeriod: 60      # Wait 60s before scaling down
  minReplicaCount: 1
  maxReplicaCount: 10

  triggers:
    # Scale based on Redis queue depth
    - type: redis
      metadata:
        address: redis-master:6379
        listName: vllm:request_queue
        listLength: "50"    # Scale up when queue > 50
        index: 0
      authenticationRef:
        name: keda-redis-creds

    # Scale based on Prometheus metric
    - type: prometheus
      metadata:
        serverAddress: http://prometheus:9090
        metricName: vllm_pending_requests
        threshold: "100"     # Scale when > 100 pending requests
        query: sum(vllm_pending_requests{service="llama-2-70b"})
```

```python
# KEDA scaler for custom metrics — Python sidecar
# This runs as a sidecar and exposes metrics for KEDA to scrape
from fastapi import FastAPI
import redis

app = FastAPI()
r = redis.Redis(host="redis-master", port=6379)

@app.get("/metrics")
def metrics():
    queue_length = r.llen("vllm:request_queue")
    return {"queue_length": queue_length}

# KEDA's prometheus trigger will scrape this endpoint
```

---

## 4. GitOps Deployment with Flux

```yaml
# flux-source.yaml — GitOps source
apiVersion: source.toolkit.fluxcd.io/v1
kind: GitRepository
metadata:
  name: llm-deployments
  namespace: flux-system
spec:
  interval: 1m
  url: https://github.com/myorg/llm-deployments
  ref:
    branch: main
  secretRef:
    name: github-deploy-key
---
# flux-kustomization.yaml
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata:
  name: llm-serving
  namespace: flux-system
spec:
  interval: 5m
  path: ./vllm/production
  prune: true
  sourceRef:
    kind: GitRepository
    name: llm-deployments
  validation: server-side  # Dry-run before apply
```

```yaml
# vllm/production/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: llm-serving
resources:
  - namespace.yaml
  - vllm-deployment.yaml
  - service.yaml
  - scaled-object.yaml
images:
  - name: vllm/vllm-openai
    newTag: v0.5.3  # Update to pin version
configMapGenerator:
  - name: vllm-config
    literals:
      - VLLM_LOG_LEVEL=INFO
      - VLLM_TRUST_REMOTE_CODE=true
```

---

## 5. Helm Deployment (Alternative to Operator)

```bash
# Add the vLLM Helm repo
helm repo add vllm https://vllm.github.io/helm-charts
helm repo update

# Install vLLM with Helm
helm install llama-70b vllm/vllm \
  --namespace llm-serving \
  --create-namespace \
  --set model=meta-llama/Llama-2-70b-hf \
  --set tensorParallelSize=4 \
  --set gpuMemoryUtilization=0.85 \
  --set maxModelLen=8192 \
  --set replicaCount=2 \
  --set resources.limits.nvidia.com/gpu=4 \
  --values values-70b.yaml

# Upgrade
helm upgrade llama-70b vllm/vllm \
  --set model=meta-llama/Llama-2-70b-chat-hf \
  --set image.tag=v0.5.4

# Rollback
helm rollback llama-70b 1
```

```yaml
# values-70b.yaml
model: meta-llama/Llama-2-70b-hf

replicaCount: 2

image:
  repository: vllm/vllm-openai
  tag: v0.5.3
  pullPolicy: IfNotPresent

tensorParallelSize: 4
pipelineParallelSize: 1
gpuMemoryUtilization: 0.85
maxModelLen: 8192
enableChunkedPrefill: true

service:
  type: ClusterIP
  port: 8000

resources:
  limits:
    nvidia.com/gpu: 4
    memory: 64Gi
  requests:
    nvidia.com/gpu: 4
    memory: 32Gi

autoscaling:
  enabled: true
  minReplicas: 1
  maxReplicas: 10
  targetGPUUtilization: 75

nodeSelector:
  gpu.vendor: nvidia

tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
```

---

## 6. Observability for vLLM on K8s

```yaml
# Pod monitor for Prometheus scraping vLLM metrics
apiVersion: monitoring.coreos.com/v1
kind: PodMonitor
metadata:
  name: vllm-metrics
  namespace: llm-serving
spec:
  selector:
    matchLabels:
      app: llama-2-70b
  podMetricsEndpoints:
    - port: 8001              # vLLM metrics port
      path: /metrics
      interval: 15s
```

```yaml
# Grafana dashboard for vLLM
apiVersion: v1
kind: ConfigMap
metadata:
  name: vllm-grafana-dashboard
  namespace: monitoring
data:
  vllm-dashboard.json: |
    {
      "dashboard": {
        "title": "vLLM on Kubernetes",
        "panels": [
          {
            "title": "GPU Utilization",
            "type": "gauge",
            "targets": [{"expr": "gpu_utilization{service=\"llama-2-70b\"}"}]
          },
          {
            "title": "Throughput (tokens/sec)",
            "type": "timeseries",
            "targets": [{"expr": "rate(vllm_tokens_total[5m])"}]
          },
          {
            "title": "Pending Requests (Queue Depth)",
            "type": "timeseries",
            "targets": [{"expr": "vllm_pending_requests{service=\"llama-2-70b\"}"}]
          },
          {
            "title": "KV Cache Memory",
            "type": "gauge",
            "targets": [{"expr": "vllm_kv_cache_memory_bytes / vllm_gpu_memory_total_bytes"}]
          },
          {
            "title": "Time per Token (ms)",
            "type": "timeseries",
            "targets": [{"expr": "rate(vllm_generation_duration_sum[5m]) / rate(vllm_generation_duration_count[5m]) * 1000"}]
          }
        ]
      }
    }
```

---

## Exercises

### Exercise 1: Deploy vLLM with Helm

Deploy a 7B model with Helm on Kubernetes. Configure HPA based on GPU utilization. Run a load test and observe auto-scaling behavior.

### Exercise 2: GitOps for vLLM

Set up Flux to deploy vLLM from a Git repository. Make a change (update replica count), commit, and verify Flux syncs the change.

### Exercise 3: KEDA Queue-Based Scaling

Set up KEDA to scale vLLM based on a Redis queue. Configure scale-up and scale-down thresholds and verify the behavior under load.

---

## Next Step

This completes **Stage 7A — vLLM Deep Dive**. Continue to **Stage 7B — LLM Inference on Kubernetes** for the broader Kubernetes ecosystem around LLM serving: KServe, Triton, GPU scheduling, networking, and cost optimization.
