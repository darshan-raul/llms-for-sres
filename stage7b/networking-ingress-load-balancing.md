---
title: "7B-4 — Ingress, Networking, and Load Balancing"
description: Kubernetes networking for LLM inference — ingress controllers, gRPC, WebSocket support, and load balancing strategies for high-throughput LLM serving
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, networking, ingress, load-balancing, grpc, websocket, istio, nginx]
---

# 7B-4 — Ingress, Networking, and Load Balancing

**Module:** stage7b/networking-ingress-load-balancing.md  
**Goal:** Configure networking for LLM inference on Kubernetes — ingress controllers, gRPC, WebSocket support, and load balancing strategies.  
**Prerequisites:** stage7b/gpu-scheduling-resource-management.md

---

## 1. LLM Inference Networking Requirements

LLM inference has unique networking requirements:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM NETWORKING REQUIREMENTS                                │
│                                                             │
│  1. LARGE PAYLOADS                                        │
│     Prompts can be 8K-32K tokens (50KB-200KB)              │
│     → Need large body size limits                          │
│     → Need high proxy buffer sizes                          │
│                                                             │
│  2. LONG-LASTING CONNECTIONS                               │
│     Token generation takes 10-60 seconds                    │
│     → Need long timeouts                                   │
│     → Need streaming support                               │
│                                                             │
│  3. BIDIRECTIONAL STREAMING                               │
│     Server-Sent Events (SSE) for streaming tokens           │
│     → Need WebSocket or SSE support                        │
│     → Ingress must not buffer streaming responses          │
│                                                             │
│  4. HTTP/2 AND GRPC                                        │
│     OpenAI API uses HTTP/1.1 or HTTP/2                     │
│     → Need gRPC support for some inference servers         │
│                                                             │
│  5. CONNECTION REUSE                                       │
│     Many concurrent long-lived connections                  │
│     → Connection pooling                                    │
│     → Keepalive settings                                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. NGINX Ingress for LLM

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: vllm-ingress
  namespace: llm-serving
  annotations:
    # Large body size (prompts can be 200KB+)
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"

    # Long timeouts (LLM generation can take 60s+)
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300"
    nginx.ingress.kubernetes.kubernetes.io/proxy-send-timeout: "300"
    nginx.ingress.kubernetes.io/proxy-connect-timeout: "60"

    # Streaming
    nginx.ingress.kubernetes.io/configuration-snippet: |
      proxy_buffering off;
      proxy_cache off;
      chunked_transfer_encoding on;

    # Connection management
    nginx.ingress.kubernetes.io/upstream-keepalive-timeout: "120"
    nginx.ingress.kubernetes.io/upstream-keepalive-requests: "1000"

    # Rate limiting
    nginx.ingress.kubernetes.io/limit-rps: "50"
    nginx.ingress.kubernetes.io/limit-connections: "100"

spec:
  ingressClassName: nginx
  tls:
    - hosts:
        - api.llm.internal.example.com
      secretName: llm-tls
  rules:
    - host: api.llm.internal.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: vllm-service
                port:
                  number: 8000
```

---

## 3. Istio Service Mesh

For more sophisticated traffic management, Istio provides fine-grained control:

```yaml
# VirtualService with traffic splitting
apiVersion: networking.istio.io/v1alpha3
kind: VirtualService
metadata:
  name: vllm-virtual-service
  namespace: llm-serving
spec:
  hosts:
    - vllm.llm-serving.svc.cluster.local
    - api.llm.example.com
  gateways:
    - llm-gateway
  http:
    - match:
        - headers:
            x-canary:
              exact: "true"
      route:
        - destination:
            host: vllm-v2.llm-serving.svc.cluster.local
            port:
              number: 8000
          weight: 100
    - route:
        - destination:
            host: vllm-v1.llm-serving.svc.cluster.local
            port:
              number: 8000
          weight: 100
---
# DestinationRule for connection pooling
apiVersion: networking.istio.io/v1alpha3
kind: DestinationRule
metadata:
  name: vllm-destination-rule
  namespace: llm-serving
spec:
  host: vllm.llm-serving.svc.cluster.local
  trafficPolicy:
    connectionPool:
      tcp:
        maxConnections: 1000
        connectTimeout: 60s
        idleTimeout: 3600s
      http:
        h2UpgradePolicy: UPGRADE
        http1MaxPendingRequests: 1000
        http2MaxRequests: 1000
        maxRequestsPerConnection: 1000
    loadBalancer:
      simple: LEAST_CONN  # Route to least loaded
      localityLbSetting:
        enabled: true
    outlierDetection:
      consecutive5xxErrors: 5
      interval: 30s
      baseEjectionTime: 30s
```

---

## 4. gRPC Ingress for Triton

Triton supports gRPC for high-performance inference:

```yaml
# gRPC Ingress with Istio
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: triton-grpc-ingress
  namespace: llm-serving
  annotations:
    nginx.ingress.kubernetes.io/backend-protocol: GRPC
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
    nginx.ingress.kubernetes.io/global-rate-limit: "1000"
    nginx.ingress.kubernetes.io/global-rate-limit-window: "1s"
spec:
  ingressClassName: nginx
  tls:
    - hosts:
        - triton.llm.example.com
      secretName: triton-tls
  rules:
    - host: triton.llm.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: triton-grpc-service
                port:
                  number: 8001  # gRPC port
```

```yaml
# Service for Triton gRPC
apiVersion: v1
kind: Service
metadata:
  name: triton-grpc-service
  namespace: llm-serving
spec:
  type: ClusterIP
  selector:
    app: triton
  ports:
    - name: grpc
      port: 8001
      targetPort: 8001
      protocol: TCP
```

---

## 5. Load Balancing Strategies

```
┌─────────────────────────────────────────────────────────────┐
│ LOAD BALANCING FOR LLM INFERENCE                           │
│                                                             │
│  ROUND ROBIN:                                               │
│  → Simple, works for stateless inference                   │
│  → Problem: variable request length = uneven load         │
│                                                             │
│  LEAST CONN:                                               │
│  → Routes to pod with fewest active requests              │
│  → Better for variable-length requests                    │
│  → Best for: most LLM serving scenarios                   │
│                                                             │
│  LEAST REQUEST (L7):                                       │
│  → Routes based on current request queue depth             │
│  → Even better for very heterogeneous workloads            │
│                                                             │
│  WEIGHTED:                                                 │
│  → Route based on pod capacity (larger pods = more weight)│
│  → Use with VPA for right-sized pods                      │
│                                                             │
│  POD LABEL BASED:                                          │
│  → Route based on pod labels (model version, GPU type)    │
│  → Use for: multi-version deployments                     │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# Service with session affinity (if needed for stateful scenarios)
apiVersion: v1
kind: Service
metadata:
  name: vllm-service
  namespace: llm-serving
spec:
  type: ClusterIP
  sessionAffinity: ClientIP  # or "None"
  sessionAffinityConfig:
    clientIP:
      timeoutSeconds: 3600
  externalTrafficPolicy: Cluster  # or "Local" to preserve client IP
  selector:
    app: vllm
  ports:
    - name: http
      port: 8000
      targetPort: 8000
```

---

## 6. External Load Balancer (Cloud)

```yaml
# AWS: Use NLB for high performance
apiVersion: v1
kind: Service
metadata:
  name: vllm-nlb
  namespace: llm-serving
  annotations:
    service.beta.kubernetes.io/aws-load-balancer-type: "nlb"
    service.beta.kubernetes.io/aws-load-balancer-proxy-protocol: "*"
    service.beta.kubernetes.io/aws-load-balancer-backend-protocol: "tcp"
spec:
  type: LoadBalancer
  selector:
    app: vllm
  ports:
    - name: http
      port: 8000
      targetPort: 8000
---
# GCP: Use global load balancer with CDN
apiVersion: v1
kind: Service
metadata:
  name: vllm-gcp-lb
  namespace: llm-serving
  annotations:
    cloud.google.com/backend-config: '{"default": "vllm-backend"}'
spec:
  type: NodePort
  selector:
    app: vllm
  ports:
    - name: http
      port: 8000
      targetPort: 8000
---
apiVersion: compute.cnrm.cloud.google.com/v1beta1
kind: BackendService
metadata:
  name: vllm-backend
  namespace: llm-serving
spec:
  protocol: HTTP
  loadBalancingScheme: EXTERNAL_MANAGED
  healthChecks:
    - ref:
        name: vllm-health-check
  backends:
    - groupRef:
        name: neg-vllm
      balancingMode: UTILIZATION
      maxUtilization: 80
```

---

## Exercises

### Exercise 1: NGINX Ingress for Streaming

Configure NGINX ingress for streaming LLM responses. Verify: (1) SSE streams without buffering, (2) large prompts work, (3) timeouts are appropriate.

### Exercise 2: Istio Traffic Management

Set up Istio with canary routing. Deploy v1 and v2 of a model, split traffic 90/10, and verify routing works.

### Exercise 3: Multi-Region Load Balancing

Design a multi-region LLM serving architecture with route53 latency-based routing and regional deployments.

---

## Next Step

Continue to [helm-charts-gitops.md](./helm-charts-gitops.md) — Helm charts, Kustomize, and GitOps for managing LLM deployments declaratively.
