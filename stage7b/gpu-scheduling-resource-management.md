---
title: "7B-3 — GPU Scheduling and Resource Management"
description: GPU scheduling on Kubernetes — device plugins, node resource allocation, bin-packing, and gang scheduling for distributed training and inference
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, gpu-scheduling, device-plugin, bin-packing, gang-scheduling, topology, node-resource]
---

# 7B-3 — GPU Scheduling and Resource Management

**Module:** stage7b/gpu-scheduling-resource-management.md  
**Goal:** Master GPU scheduling on Kubernetes — device plugins, node resource allocation, bin-packing, and gang scheduling for multi-GPU workloads.  
**Prerequisites:** stage7b/kserve-triton-servers.md

---

## 1. NVIDIA Device Plugin on Kubernetes

The NVIDIA Device Plugin exposes GPU resources to Kubernetes so pods can request GPUs.

```bash
# Install NVIDIA Device Plugin
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.6/nvidia-device-plugin.yml

# Verify it's running
kubectl get pods -n kube-system -l name=nvidia-device-plugin
```

```yaml
# Custom resource naming (if you need multiple GPU types)
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: nvidia-device-plugin
  namespace: kube-system
spec:
  template:
    spec:
      containers:
        - name: nvidia-device-plugin
          image: nvcr.io/nvidia/k8s-device-plugin:v0.14.6
          args:
            - --config-file=/etc/kubernetes/nvidia-device-plugin/config.yaml
          env:
            - name: FAIL_ON_INIT_ERROR
              value: "false"
          volumeMounts:
            - name: config
              mountPath: /etc/kubernetes/nvidia-device-plugin
      volumes:
        - name: config
          configMap:
            name: nvidia-device-plugin-config
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: nvidia-device-plugin-config
  namespace: kube-system
data:
  config.yaml: |
    version: v1
    sharing:
      timeSlicing:
        resources:
          - name: nvidia.com/gpu
            replicas: 4  # 1 physical GPU = 4 time-sliced "GPUs"
```

---

## 2. Requesting GPUs in Pods

```yaml
# Request 1 GPU
resources:
  limits:
    nvidia.com/gpu: 1

# Request 2 GPUs (for tensor parallelism)
resources:
  limits:
    nvidia.com/gpu: 2

# Request GPU with specific memory
# Note: Kubernetes doesn't natively track GPU memory,
# so this requires custom scheduling logic
resources:
  limits:
    nvidia.com/gpu: 1
    # For actual GPU memory tracking, use nvidia.com/gpu-memory
    nvidia.com/gpu-memory: "16Gi"
```

```bash
# Check GPU capacity
kubectl describe node gpu-node-1 | grep -A10 "Capacity"
# Output:
# nvidia.com/gpu:        4
# nvidia.com/gpu-memory: 65536Mi

# Pod with time-sliced GPUs (for development)
# Shares 1 GPU among multiple small workloads
resources:
  limits:
    nvidia.com/gpu: 1  # Gets 1/4 of physical GPU
```

---

## 3. GPU Topology-Aware Scheduling

When running multi-GPU workloads, GPU-to-GPU topology matters:

```
┌─────────────────────────────────────────────────────────────┐
│ GPU TOPOLOGY (8-GPU Node: 4 GPUs × 2 NVLink domains)      │
│                                                             │
│  ┌──────────────────┐  ┌──────────────────┐              │
│  │ GPU 0 ─── NVLink │ GPU 1 ─── NVLink │              │
│  │   │        ↕      │   │        ↕      │              │
│  │  PCIe   GPU 0 ↔ GPU 1 │  PCIe              │
│  │   │               │   │               │              │
│  │ GPU 2 ─── NVLink │ GPU 3 ─── NVLink │              │
│  └──────────────────┘  └──────────────────┘              │
│                                                             │
│  Same NVLink domain: GPU 0 ↔ GPU 1 (600 GB/s)             │
│  Cross NVLink:      GPU 0 ↔ GPU 2 (via PCIe, ~50 GB/s)   │
│                                                             │
│  For TP=2: schedule on (GPU 0, GPU 1) or (GPU 2, GPU 3)   │
│  NOT on (GPU 0, GPU 2) — would be slower                  │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# node-feature-discovery (NFD) for topology labels
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: nfd-master
  namespace: node-feature-discovery
spec:
  ...
---
# Node gets labeled with GPU topology
kubectl get nodes gpu-node-1 -o jsonpath='{.metadata.labels}' | jq '.'
# Output includes:
#   nvidia.com/gpu.topology: "4x1"
#   nvidia.com/gpu.memory: "65536Mi"
```

```python
# PyTorch NCCL topology detection (for distributed training)
import torch.distributed as dist

# Set NCCL_IGNORE_DISABLED_PU to use topology info
import os
os.environ["NCCL_TOPOLOGY_FILE"] = "/etc/kubernetes/nvidia/topology.conf"

# Or detect topology programmatically
import torch

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}")
        print(f"  Total memory: {props.total_memory / 1024**3:.1f} GB")
        print(f"  Compute capability: {props.major}.{props.minor}")
```

---

## 4. Bin-Packing for GPU Nodes

Bin-packing = pack as many pods as possible onto each GPU node to maximize utilization.

```yaml
# ClusterAutoscaler — bin-packs workloads onto existing nodes
apiVersion: autoscaling/v1
kind: HorizontalPodAutoscaler
metadata:
  name: cluster-autoscaler
  namespace: kube-system
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: cluster-autoscaler
  minReplicas: 1
  maxReplicas: 10
---
# Descheduler — rebalances pods periodically
apiVersion: descheduler/v1alpha1
kind: Descheduler
metadata:
  name: descheduler
  namespace: kube-system
spec:
  strategies:
    RemoveDuplicates:
      enabled: true
    RemovePodsViolatingNodeAffinity:
      enabled: true
      params:
        nodeAffinityType:
          - requiredDuringSchedulingIgnoredDuringExecution
    RemovePodsViolatingTopologySpreadConstraint:
      enabled: true
```

```yaml
# Limit pod density per node (best practice for GPU nodes)
apiVersion: v1
kind: LimitRange
metadata:
  name: gpu-limit-range
  namespace: llm-serving
spec:
  limits:
    - type: Pod
      max: 4  # Max 4 pods per node in this namespace
```

---

## 5. Gang Scheduling for Distributed Training

Distributed training (TP/PP) requires ALL GPUs to be available simultaneously — if one pod can't schedule, the whole job fails.

Standard Kubernetes scheduling: pods are scheduled one by one, which can cause deadlock.

**Gang scheduling**: schedule all pods together or none.

```yaml
# Volcano Scheduler — gang scheduling for distributed workloads
# Install Volcano
kubectl apply -f https://raw.githubusercontent.com/volcano-sh/volcano/v1.8.0/installer/volcano-development.yaml

# PodGroup for gang scheduling
apiVersion: scheduling.volcano.sh/v1beta1
kind: PodGroup
metadata:
  name: llama-training-job
  namespace: llm-training
spec:
  minMember: 4  # All 4 pods must schedule together
  minResources:
    nvidia.com/gpu: "4"
  queue: default
---
# Job with gang scheduling
apiVersion: batch.volcano.sh/v1alpha1
kind: Job
metadata:
  name: llama-training
  namespace: llm-training
spec:
  minAvailable: 4  # Must have 4 GPUs to start
  tasks:
    - name: trainer
      replicas: 4
      template:
        spec:
          containers:
            - name: training
              image: my-registry/llama-training:latest
              command:
                - torchrun
                - --nnodes=1
                - --nproc_per_node=4
                - train.py
              resources:
                limits:
                  nvidia.com/gpu: 1
          nodeSelector:
            gpu.vendor: nvidia
          tolerations:
            - key: nvidia.com/gpu
              operator: Exists
              effect: NoSchedule
```

---

## 6. Vertical Pod Autoscaler (VPA) for GPU

VPA adjusts pod resource requests based on actual usage — useful for right-sizing GPU workloads.

```yaml
# VPA for vLLM pods
apiVersion: autoscaling.k8s.io/v1
kind: VerticalPodAutoscaler
metadata:
  name: vllm-vpa
  namespace: llm-serving
spec:
  targetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-llama-7b
  updatePolicy:
    updateMode: "Off"  # "Off" = just recommend, don't apply
    # Use "Auto" in non-production environments
  resourcePolicy:
    containerPolicies:
      - containerName: vllm
        minAllowed:
          nvidia.com/gpu: 1
        maxAllowed:
          nvidia.com/gpu: 4
        ControlledResources:
          - nvidia.com/gpu
          - memory
```

---

## Exercises

### Exercise 1: GPU Node Setup

Set up a GPU node with NFD labels. Verify GPU topology is detected and pods schedule correctly with node selectors.

### Exercise 2: Gang Scheduling

Deploy a distributed training job that requires 4 GPUs. Configure Volcano for gang scheduling and observe behavior when only 3 GPUs are available.

### Exercise 3: Bin-Packing Optimization

Analyze your GPU node utilization. Use VPA recommendations to right-size vLLM pod resource requests and maximize pod density.

---

## Next Step

Continue to [networking-ingress-load-balancing.md](./networking-ingress-load-balancing.md) — Kubernetes networking for LLM inference, ingress controllers, and load balancing strategies.
