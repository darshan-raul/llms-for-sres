---
title: "7B-5 — Helm Charts, Kustomize, and GitOps for LLM Deployments"
description: Declarative LLM deployment management — Helm charts, Kustomize overlays, and GitOps workflows with Flux and ArgoCD
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, helm, kustomize, gitops, flux, argocd, deployment, cicd]
---

# 7B-5 — Helm Charts, Kustomize, and GitOps for LLM Deployments

**Module:** stage7b/helm-charts-gitops.md  
**Goal:** Manage LLM deployments declaratively — Helm charts, Kustomize overlays, and GitOps workflows with Flux and ArgoCD.  
**Prerequisites:** stage7b/networking-ingress-load-balancing.md

---

## 1. Helm for vLLM Deployments

Helm is the package manager for Kubernetes — templated, versioned, upgradeable.

```bash
# Install vLLM with Helm
helm repo add vllm https://vllm.github.io/helm-charts
helm repo update

# Search for vLLM charts
helm search repo vllm

# Install with default values
helm install llama-7b vllm/vllm \
  --namespace llm-serving \
  --create-namespace \
  --set model=meta-llama/Llama-2-7b-hf

# Install with custom values
helm install llama-7b vllm/vllm \
  --namespace llm-serving \
  --values values-production.yaml

# Upgrade
helm upgrade llama-7b vllm/vllm \
  --namespace llm-serving \
  --values values-production-v2.yaml

# Rollback
helm rollback llama-7b 1 --namespace llm-serving

# List releases
helm list -n llm-serving
helm history llama-7b -n llm-serving
```

---

## 2. vLLM Helm Chart Values

```yaml
# values-production.yaml
# Comprehensive vLLM Helm chart configuration

# Model configuration
model: meta-llama/Llama-2-7b-hf
image:
  repository: vllm/vllm-openai
  tag: latest
  pullPolicy: IfNotPresent

# Scaling
replicas: 2
autoscaling:
  enabled: true
  minReplicas: 1
  maxReplicas: 10
  targetGPUUtilization: 75

# GPU and compute
tensorParallelSize: 2
pipelineParallelSize: 1
gpuMemoryUtilization: 0.85
maxModelLen: 8192
enableChunkedPrefill: true

# Resources
resources:
  limits:
    nvidia.com/gpu: "2"
    memory: 64Gi
    cpu: "8"
  requests:
    nvidia.com/gpu: "2"
    memory: 32Gi
    cpu: "4"

# Service
service:
  type: ClusterIP
  port: 8000

# Ingress
ingress:
  enabled: true
  className: nginx
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300"
  hosts:
    - host: api.llm.example.com
      paths:
        - path: /
          pathType: Prefix

# Pod scheduling
nodeSelector:
  gpu.vendor: nvidia
tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
affinity:
  podAntiAffinity:
    preferredDuringSchedulingIgnoredDuringExecution:
      - weight: 100
        podAffinityTerm:
          labelSelector:
            matchLabels:
              app: vllm
          topologyKey: kubernetes.io/hostname

# Health
healthPort: 8000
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

# Security
secretRef: hf-token
podSecurityContext:
  runAsNonRoot: true
  fsGroup: 1000
securityContext:
  capabilities:
    drop:
      - ALL

# Extra arguments
extraArgs:
  - --enforce-eager
  - --enable-chunked-prefill

# Persistence
persistence:
  enabled: true
  storageClass: fast-ssd
  size: 50Gi
```

---

## 3. Kustomize for Environment Overlays

Kustomize is built into kubectl — no extra install, declarative overlays.

```
llm-deployments/
├── base/
│   ├── kustomization.yaml
│   ├── deployment.yaml
│   ├── service.yaml
│   └── ingress.yaml
├── overlays/
│   ├── development/
│   │   ├── kustomization.yaml
│   │   └── replica-count.yaml
│   ├── staging/
│   │   ├── kustomization.yaml
│   │   └── resources.yaml
│   └── production/
│       ├── kustomization.yaml
│       ├── resources.yaml
│       └── replicas.yaml
```

```yaml
# base/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: llm-serving
resources:
  - deployment.yaml
  - service.yaml
  - ingress.yaml
commonLabels:
  app: vllm
  managed-by: kustomize
images:
  - name: vllm/vllm-openai
    newTag: v0.5.0
```

```yaml
# base/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm
  template:
    metadata:
      labels:
        app: vllm
    spec:
      containers:
        - name: vllm
          image: vllm/vllm-openai:v0.5.0
          args:
            - --model=$(MODEL)
            - --tensor-parallel-size=1
            - --gpu-memory-utilization=0.85
          env:
            - name: MODEL
              value: meta-llama/Llama-2-7b-hf
          resources:
            limits:
              nvidia.com/gpu: 1
```

```yaml
# overlays/production/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: llm-serving
nameSuffix: -prod

bases:
  - ../../base

patchesStrategicMerge:
  - replicas.yaml
  - resources.yaml

images:
  - name: vllm/vllm-openai
    newTag: v0.5.3

commonLabels:
  environment: production
```

```yaml
# overlays/production/replicas.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm
spec:
  replicas: 4
```

```yaml
# overlays/production/resources.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm
spec:
  template:
    spec:
      containers:
        - name: vllm
          resources:
            limits:
              nvidia.com/gpu: "2"
              memory: 64Gi
```

```bash
# Apply with kustomize
kubectl apply -k llm-deployments/overlays/production

# Diff before apply
kubectl diff -k llm-deployments/overlays/production

# Build to see rendered output
kubectl kustomize llm-deployments/overlays/production
```

---

## 4. GitOps with Flux

```bash
# Install Flux
curl -s https://toolkit.fluxcd.io/install.sh | bash

# Bootstrap
flux bootstrap github \
  --owner=myorg \
  --repository=llm-deployments \
  --path=./clusters/production \
  --personal
```

```yaml
# clusters/production/llm-serving.yaml — namespace
apiVersion: v1
kind: Namespace
metadata:
  name: llm-serving
---
# clusters/production/vllm-deployment.yaml
apiVersion: kustomize.toolkit.fluxcd.io/v1beta2
kind: Kustomization
metadata:
  name: vllm
  namespace: llm-serving
spec:
  interval: 5m
  path: ./overlays/production
  prune: true
  wait: true
  sourceRef:
    kind: GitRepository
    name: llm-deployments
    namespace: flux-system
  healthChecks:
    - apiVersion: apps/v1
      kind: Deployment
      name: vllm
      namespace: llm-serving
```

```bash
# Add a new model version
# Edit overlays/production/kustomization.yaml
# flux automatically syncs within 5 minutes, or:
flux reconcile kustomization vllm -n llm-serving
```

---

## 5. GitOps with ArgoCD

```yaml
# ArgoCD Application
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: vllm-production
  namespace: argocd
spec:
  project: llm
  source:
    repoURL: https://github.com/myorg/llm-deployments.git
    targetRevision: main
    path: overlays/production
  destination:
    server: https://kubernetes.default.svc
    namespace: llm-serving
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
      allowEmpty: false
    syncOptions:
      - CreateNamespace=true
      - PrunePropagationPolicy=foreground
    retry:
      limit: 5
      backoff:
        duration: 5s
        factor: 2
        maxDuration: 3m
```

```yaml
# ArgoCD AppProject
apiVersion: argoproj.io/v1alpha1
kind: AppProject
metadata:
  name: llm
  namespace: argocd
spec:
  description: LLM deployments
  sourceRepos:
    - https://github.com/myorg/llm-deployments.git
  destinations:
    - namespace: llm-serving
      server: https://kubernetes.default.svc
  clusterResourceWhitelist:
    - group: ""
      kind: Namespace
  namespaceResourceBlacklist:
    - group: ""
      kind: ResourceQuota
```

---

## 6. Image Automation with Flux

```yaml
# Image policy — automatically update when new vLLM versions are released
apiVersion: image.toolkit.fluxcd.io/v1beta2
kind: ImagePolicy
metadata:
  name: vllm
  namespace: llm-serving
spec:
  imageRepositoryRef:
    name: vllm
  policy:
    semver:
      range: 0.5.x  # Stay on 0.5.x releases
---
apiVersion: image.toolkit.fluxcd.io/v1beta2
kind: ImageRepository
metadata:
  name: vllm
  namespace: llm-serving
spec:
  image: vllm/vllm-openai
  interval: 1h
  secretRef:
    name: docker-hub-credentials
---
# When new image is available, Flux updates the kustomization
# and triggers a rollout automatically
```

---

## Exercises

### Exercise 1: Build a vLLM Helm Chart

Create a Helm chart for vLLM with: (1) configurable model, (2) configurable replicas and autoscaling, (3) Ingress with appropriate annotations.

### Exercise 2: Kustomize Overlays

Create base + overlays (dev/staging/prod) using Kustomize. Configure: (1) different replica counts, (2) different resource limits, (3) different model versions.

### Exercise 3: Flux GitOps Setup

Set up Flux for a GitOps workflow: (1) bootstrap Flux on a cluster, (2) create a Kustomization, (3) make a code change and verify Flux syncs it.

---

## Next Step

Continue to [cost-optimization-spot-instances.md](./cost-optimization-spot-instances.md) — reducing LLM serving costs with spot instances, node pools, and right-sizing.
