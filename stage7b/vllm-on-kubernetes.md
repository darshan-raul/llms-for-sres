---
title: "7B-1 — vLLM on Kubernetes"
description: Deploying vLLM on Kubernetes — pod specs, GPU resource management, networking, and production deployment patterns
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, k8s, vllm, deployment, gpu, networking, production]
---

# 7B-1 — vLLM on Kubernetes

**Module:** stage7b/vllm-on-kubernetes.md  
**Goal:** Deploy vLLM on Kubernetes — pod specifications, GPU resource management, networking, and production deployment patterns.  
**Prerequisites:** stage7a/vllm-operator-k8s-integration.md

---

## 1. The vLLM Container

vLLM provides an official Docker image with everything pre-installed:

```bash
# Official vLLM image
docker pull vllm/vllm-openai:latest

# The image includes:
# - CUDA 12.1+
# - PyTorch 2.x
# - vLLM serving engine
# - OpenAI-compatible API server
```

```yaml
# Basic vLLM pod spec
apiVersion: v1
kind: Pod
metadata:
  name: vllm-llama-7b
  namespace: llm-serving
  labels:
    app: vllm
    model: llama-2-7b
spec:
  containers:
    - name: vllm
      image: vllm/vllm-openai:latest
      imagePullPolicy: IfNotPresent

      # Model to serve
      env:
        - name: VLLM_MODEL
          value: "meta-llama/Llama-2-7b-hf"
        - name: HF_TOKEN
          valueFrom:
            secretKeyRef:
              name: hf-token
              key: token

      # vLLM configuration
      args:
        - --model
        - $(VLLM_MODEL)
        - --tokenizer
        - $(VLLM_MODEL)
        - --tensor-parallel-size
        - "1"
        - --gpu-memory-utilization
        - "0.85"
        - --max-model-len
        - "8192"
        - --port
        - "8000"
        - --host
        - "0.0.0.0"

      ports:
        - containerPort: 8000
          name: http

      # GPU resources
      resources:
        limits:
          nvidia.com/gpu: 1
          memory: 32Gi
        requests:
          nvidia.com/gpu: 1
          memory: 16Gi

      # Health checks
      livenessProbe:
        httpGet:
          path: /health
          port: 8000
        initialDelaySeconds: 60
        periodSeconds: 30
      readinessProbe:
        httpGet:
          path: /health
          port: 8000
        initialDelaySeconds: 30
        periodSeconds: 10

  # Schedule on GPU nodes
  nodeSelector:
    gpu.vendor: nvidia
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
```

---

## 2. GPU Node Management

```yaml
# NodeSelector: label your GPU nodes
apiVersion: v1
kind: Node
metadata:
  name: gpu-node-1
  labels:
    gpu.vendor: nvidia
    gpu.count: "4"
    gpu.memory: 80Gi
    topology.kubernetes.io/zone: us-east-1a
spec:
  taints:
    - key: nvidia.com/gpu
      effect: NoSchedule
      # Remove this taint if you want non-GPU workloads on GPU nodes
```

```bash
# Label GPU nodes
kubectl label node gpu-node-1 gpu.vendor=nvidia
kubectl label node gpu-node-1 gpu.count=4
kubectl label node gpu-node-1 gpu.memory=80Gi

# Check GPU node capacity
kubectl describe node gpu-node-1 | grep -A5 "Allocated resources"

# Check GPU status
kubectl get nodes -l gpu.vendor=nvidia --show-labels
```

```yaml
# Pod with topology spread (multi-AZ for HA)
apiVersion: v1
kind: Pod
metadata:
  name: vllm-llama-7b
spec:
  topologySpreadConstraints:
    - maxSkew: 1
      topologyKey: topology.kubernetes.io/zone
      whenUnsatisfiable: DoNotSchedule
      labelSelector:
        matchLabels:
          app: vllm
  affinity:
    podAntiAffinity:
      preferredDuringSchedulingIgnoredDuringExecution:
        - weight: 100
          podAffinityTerm:
            labelSelector:
              matchLabels:
                app: vllm
            topologyKey: kubernetes.io/hostname
```

---

## 3. Multi-GPU Deployment (7B on 2 GPUs)

```yaml
# Deployment with 2 replicas (4 GPUs total = 2 per replica)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-llama-7b
  namespace: llm-serving
spec:
  replicas: 2
  selector:
    matchLabels:
      app: vllm
      model: llama-2-7b
  template:
    metadata:
      labels:
        app: vllm
        model: llama-2-7b
    spec:
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          env:
            - name: VLLM_MODEL
              value: "meta-llama/Llama-2-7b-hf"
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef:
                  name: hf-token
                  key: token
          args:
            - --model
            - $(VLLM_MODEL)
            - --tensor-parallel-size
            - "2"              # 2 GPUs per replica
            - --gpu-memory-utilization
            - "0.85"
            - --max-model-len
            - "8192"
            - --port
            - "8000"
          resources:
            limits:
              nvidia.com/gpu: "2"
              memory: 64Gi
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 60
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 30
      nodeSelector:
        gpu.vendor: nvidia
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
```

---

## 4. Service and Ingress

```yaml
# ClusterIP Service for internal access
apiVersion: v1
kind: Service
metadata:
  name: vllm-llama-7b
  namespace: llm-serving
  labels:
    app: vllm
spec:
  type: ClusterIP
  selector:
    app: vllm
    model: llama-2-7b
  ports:
    - name: http
      port: 8000
      targetPort: 8000
      protocol: TCP
---
# Headless service for stateful pods (if needed)
apiVersion: v1
kind: Service
metadata:
  name: vllm-llama-7b-headless
  namespace: llm-serving
spec:
  clusterIP: None  # Headless
  selector:
    app: vllm
    model: llama-2-7b
  ports:
    - name: http
      port: 8000
```

```yaml
# Ingress for external access
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: vllm-ingress
  namespace: llm-serving
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: "50m"    # Large prompts
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300"  # Long generation
    nginx.ingress.kubernetes.io/proxy-send-timeout: "300"
spec:
  ingressClassName: nginx
  rules:
    - host: llm-api.internal.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: vllm-llama-7b
                port:
                  number: 8000
  tls:
    - hosts:
        - llm-api.internal.example.com
      secretName: llm-tls-cert
```

---

## 5. Secret Management

```yaml
# HF token secret
apiVersion: v1
kind: Secret
metadata:
  name: hf-token
  namespace: llm-serving
type: Opaque
stringData:
  token: "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
---
# Using external secrets operator (ESO)
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata:
  name: hf-token-from-vault
  namespace: llm-serving
spec:
  refreshInterval: 1h
  secretStoreRef:
    name: vault-backend
    kind: ClusterSecretStore
  target:
    name: hf-token
  data:
    - secretKey: token
      remoteRef:
        key: secret/llm/huggingface
        property: token
```

---

## 6. Production Deployment Checklist

```
┌─────────────────────────────────────────────────────────────┐
│ vLLM KUBERNETES DEPLOYMENT CHECKLIST                       │
│                                                             │
│  ✅ GPU nodes labeled and schedulable                       │
│  ✅ NVIDIA Device Plugin installed                         │
│  ✅ vLLM image pulled and verified                        │
│  ✅ HF token in Secret (not ConfigMap)                     │
│  ✅ Health probes configured (liveness + readiness)        │
│  ✅ Resource limits set (GPU + memory)                     │
│  ✅ NodeSelector/Tolerations for GPU nodes                │
│  ✅ Anti-affinity for HA (multi-replica)                  │
│  ✅ PodDisruptionBudget for zero-downtime updates        │
│  ✅ Service created with correct selector                   │
│  ✅ Ingress configured with appropriate timeouts          │
│  ✅ Metrics scraping configured (Prometheus)              │
│  ✅ Alerts configured (OOM, high latency)                 │
│  ✅ Vertical Pod Autoscaler (VPA) studied                │
│  ✅ Descheduler considered for bin-packing               │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# PodDisruptionBudget for zero-downtime updates
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: vllm-llama-7b-pdb
  namespace: llm-serving
spec:
  minAvailable: 1  # Always keep at least 1 replica available
  selector:
    matchLabels:
      app: vllm
      model: llama-2-7b
```

---

## Exercises

### Exercise 1: Deploy vLLM 7B on K8s

Deploy a 7B model with 2 replicas on Kubernetes. Verify: (1) pods schedule on GPU nodes, (2) health probes work, (3) service routes traffic correctly.

### Exercise 2: Load Test and Observe

Run a load test against the deployed model. Observe: (1) GPU utilization, (2) latency under load, (3) memory usage over time.

### Exercise 3: Zero-Downtime Update

Perform a rolling update of the vLLM image. Verify: (1) PDB prevents downtime, (2) traffic routes correctly during update.

---

## Next Step

Continue to [kserve-triton-servers.md](./kserve-triton-servers.md) — KServe, Triton Inference Server, and model serving patterns on Kubernetes.
