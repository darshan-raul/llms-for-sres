---
title: "Stage 7B — LLM Inference on Kubernetes"
description: Deploying and operating LLM inference on Kubernetes — vLLM, KServe, Triton, GPU scheduling, networking, GitOps, and cost optimization
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, k8s, inference, deployment]
---

# Stage 7B — LLM Inference on Kubernetes

**Goal:** Deploy and operate LLM inference on Kubernetes — pod specs, GPU scheduling, serving operators, networking, GitOps, and FinOps.

Stage 7B is the ops complement to Stage 7A's theory.

---

## What You Will Learn

| Module | Why It Matters | Exit Criterion |
|--------|---------------|----------------|
| **vLLM on Kubernetes** | Pod specs, GPU resources, networking, production patterns | Can deploy vLLM to K8s with proper resource limits |
| **KServe and Triton Servers** | InferenceService CRD, canary routing, model ensembles | Can deploy via KServe and configure canary splits |
| **GPU Scheduling and Resource Management** | Device plugins, topology-aware scheduling, gang scheduling | Can configure TP-aware scheduling and bin-packing |
| **Networking and Load Balancing** | Ingress, streaming, gRPC, Istio traffic management | Can configure ingress for streaming + large payloads |
| **Helm, Kustomize, and GitOps** | Declarative deployments, Flux, ArgoCD | Can set up a GitOps pipeline for LLM deployments |
| **Cost Optimization** | Spot instances, node pools, VPA right-sizing, FinOps | Can reduce GPU costs 50-70% without sacrificing SLOs |

---

## Prerequisites

- stage7a/vllm-operator-k8s-integration.md (vLLM Operator)
- Basic Kubernetes knowledge (pods, services, deployments)

---

## How 7B Connects to Stage 8 (MLOps Pipeline)

```
Stage 7B: "LLMs are served reliably"
Stage 8:  "We can train and improve them systematically"
```

Serving (7B) → Model registry (8) → CI/CD (8) → Eval framework (8)

---

## Quick Reference

- **KServe** — standard InferenceService CRD, works with any model server
- **Triton** — NVIDIA's inference server, TensorRT/ONNX/PyTorch backends
- **KEDA** — event-driven autoscaling based on queue depth
- **Volcano** — gang scheduling for distributed training
- **Flux/ArgoCD** — GitOps for declarative LLM deployments
- **Karpenter** — scale-to-zero for cost optimization

---

## Status

- [x] vLLM on Kubernetes
- [x] Model Serving Operators (KServe, Triton)
- [x] GPU Scheduling and Resource Management
- [x] Ingress, Networking, and Load Balancing
- [x] Helm Charts, Kustomize, and GitOps
- [x] Cost Optimization (Spot Instances, Node Pools, Right-sizing)
