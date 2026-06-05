---
title: "7B-2 — Model Serving Operators (KServe, Triton)"
description: Model serving on Kubernetes with KServe and NVIDIA Triton — inference services, model registries, and production serving patterns
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, kserve, triton, inference-server, model-serving, istio, seldon]
---

# 7B-2 — Model Serving Operators (KServe, Triton)

**Module:** stage7b/kserve-triton-servers.md  
**Goal:** Deploy LLM models using KServe and NVIDIA Triton Inference Server — inference services, model storage, and production serving patterns.  
**Prerequisites:** stage7b/vllm-on-kubernetes.md

---

## 1. Model Serving Landscape on Kubernetes

```
┌─────────────────────────────────────────────────────────────┐
│ MODEL SERVING OPTIONS ON KUBERNETES                         │
│                                                             │
│  Dedicated vLLM Deployment:                                 │
│  → Direct vLLM pod/deployment (covered in 7B-1)           │
│  → Best performance for vLLM models                        │
│  → You manage the deployment lifecycle                    │
│                                                             │
│  KServe:                                                   │
│  → Standardized InferenceService CRD                        │
│  → Works with any framework (vLLM, TGI, TensorRT, Triton) │
│  → Built-in canary routing, transformation, explainer       │
│  → Best for: multi-framework, standardized ops             │
│                                                             │
│  NVIDIA Triton:                                            │
│  → GPU-optimized inference server                          │
│  → Supports TensorRT, ONNX, PyTorch, Python backends       │
│  → Dynamic batching, model ensemble, concurrent requests    │
│  → Best for: TensorRT-optimized models, model ensembles    │
│                                                             │
│  Seldon Core:                                              │
│  → Similar to KServe, more enterprise features             │
│  → A/B testing, multi-armed bandits, drift detection        │
│  → Best for: advanced ML use cases beyond LLMs            │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. KServe Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ KSERVE ARCHITECTURE                                        │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐ │
│  │                  Istio Service Mesh                  │ │
│  └──────────────────────┬──────────────────────────────┘ │
│                          │                                  │
│  ┌──────────────────────▼──────────────────────────────┐ │
│  │              KServe Control Plane                      │ │
│  │  - InferenceService CRD                              │ │
│  │  - Model webhook (pod injection)                     │ │
│  │  - Model size/version management                      │ │
│  └──────────────────────┬──────────────────────────────┘ │
│                          │                                  │
│  ┌──────────────────────▼──────────────────────────────┐ │
│  │              Predictor Pod                           │ │
│  │  ┌─────────────────────────────────────────────┐   │ │
│  │  │           Model Server Container             │   │ │
│  │  │  (vLLM / TGI / TensorRT / Triton)          │   │ │
│  │  └─────────────────────────────────────────────┘   │ │
│  │  ┌─────────────────────────────────────────────┐   │ │
│  │  │           Model Files (from Model Store)     │   │ │
│  │  │  s3://models/llama-2-7b/                    │   │ │
│  │  └─────────────────────────────────────────────┘   │ │
│  └─────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. KServe Installation

```bash
# Install KServe with Istio
kubectl apply -f https://github.com/kserve/kserve/releases/download/v0.12.0/kserve.yaml

# Or with Istio pre-installed
kubectl apply -f https://github.com/kserve/kserve/releases/download/v0.12.0/kserve-istio.yaml

# Verify installation
kubectl get pods -n kserve
# Should see: kserve-controller-manager-xxx running
```

```yaml
# Storage Secret for model access (S3)
apiVersion: v1
kind: Secret
metadata:
  name: model-storage-secret
  namespace: llm-serving
type: Opaque
stringData:
  AWS_ACCESS_KEY_ID: xxx
  AWS_SECRET_ACCESS_KEY: xxx
  AWS_REGION: us-east-1
---
# PersistentVolumeClaim for local model storage
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-cache-pvc
  namespace: llm-serving
spec:
  accessModes:
    - ReadWriteOnce
  storageClassName: fast-ssd
  resources:
    requests:
      storage: 100Gi
```

---

## 4. KServe InferenceService for vLLM

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama-2-7b-vllm
  namespace: llm-serving
  annotations:
    # Enable canary traffic splitting
    serving.kserve.io/enable-api-sharding: "true"
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 3
    concurrencyLimit: 10  # Max concurrent requests per replica
    vllm:
      # vLLM runtime (requires KServe vLLM plugin)
      storageUri: s3://models/llama-2-7b
      secretRef: model-storage-secret
      resources:
        limits:
          nvidia.com/gpu: 1
          memory: 32Gi
        requests:
          nvidia.com/gpu: 1
          memory: 16Gi
      args:
        - --gpu-memory-utilization=0.85
        - --max-model-len=8192
        - --tensor-parallel-size=1
```

```bash
# Alternative: raw Pod spec for custom serving (works with any image)
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama-2-7b-vllm
  namespace: llm-serving
spec:
  predictor:
    componentSpec:
      replicas: 2
      containers:
        - name: kserve-inference
          image: vllm/vllm-openai:latest
          env:
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef:
                  name: hf-token
                  key: token
          args:
            - --model
            - meta-llama/Llama-2-7b-hf
            - --tensor-parallel-size
            - "1"
            - --gpu-memory-utilization
            - "0.85"
            - --max-model-len
            - "8192"
          resources:
            limits:
              nvidia.com/gpu: "1"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 60
```

---

## 5. NVIDIA Triton Inference Server

Triton is NVIDIA's inference server — optimized for GPU inference with support for multiple model formats.

```bash
# Pull Triton inference server
docker pull nvcr.io/nvidia/tritonserver:24.04-py3

# Start Triton locally
docker run --gpus=1 \
  --shm-size=1g \
  -p 8000:8000 \
  -p 8001:8001 \
  -p 8002:8002 \
  -v /models:/models \
  nvcr.io/nvidia/tritonserver:24.04-py3 \
  tritonserver --model-repository=/models
```

```yaml
# Triton on Kubernetes with GPU support
apiVersion: apps/v1
kind: Deployment
metadata:
  name: triton-llama
  namespace: llm-serving
spec:
  replicas: 2
  selector:
    matchLabels:
      app: triton
  template:
    metadata:
      labels:
        app: triton
    spec:
      containers:
        - name: triton
          image: nvcr.io/nvidia/tritonserver:24.04-py3
          args:
            - tritonserver
            - --model-repository=/models
            - --model-control-mode=explicit  # Only load models explicitly
            - --load-model=llama-2-7b
          ports:
            - containerPort: 8000  # HTTP
            - containerPort: 8001  # gRPC
            - containerPort: 8002  # Metrics
          resources:
            limits:
              nvidia.com/gpu: 1
          volumeMounts:
            - name: model-repo
              mountPath: /models
      volumes:
        - name: model-repo
          persistentVolumeClaim:
            claimName: model-repo-pvc
      nodeSelector:
        gpu.vendor: nvidia
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
```

---

## 6. Canary Deployments with KServe

```yaml
# Canary: route 10% of traffic to new version
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama-2-7b
  namespace: llm-serving
spec:
  predictor:
    # Stable version (current production)
    model:
      modelFormat:
        name: vllm
      storageUri: s3://models/llama-2-7b-v1
      resources:
        limits:
          nvidia.com/gpu: 1
  canary:
    # Canary version (new version being tested)
    modelFormat:
      name: vllm
    storageUri: s3://models/llama-2-7b-v2
    trafficPercent: 10  # 10% to canary
    resources:
      limits:
        nvidia.com/gpu: 1
```

```bash
# Check canary status
kubectl get isvc llama-2-7b -n llm-serving

# Promote canary to 100%
kubectl patch isvc llama-2-7b \
  --type=merge \
  -p '{"spec":{"canaryTrafficPercent":100}}'

# Or use Istio VirtualService for more control
apiVersion: networking.istio.io/v1alpha3
kind: VirtualService
metadata:
  name: llama-2-7b
  namespace: llm-serving
spec:
  hosts:
    - llama-2-7b.llm-serving.example.com
  http:
    - route:
        - destination:
            host: llama-2-7b-predictor-default
            port:
              number: 8000
          weight: 90
        - destination:
            host: llama-2-7b-predictor-canary
            port:
              number: 8000
          weight: 10
```

---

## Exercises

### Exercise 1: Deploy with KServe

Install KServe and deploy a vLLM model as an InferenceService. Test canary routing by deploying a v2 and splitting traffic 90/10.

### Exercise 2: Triton Model Repository

Set up a Triton model repository with a PyTorch model. Configure dynamic batching and concurrent model execution.

### Exercise 3: Ensemble Models

Design a Triton ensemble: embedding model → reranker model → LLM. Configure the inference pipeline.

---

## Next Step

Continue to [gpu-scheduling-resource-management.md](./gpu-scheduling-resource-management.md) — GPU scheduling, node resource management, and bin-packing strategies.
