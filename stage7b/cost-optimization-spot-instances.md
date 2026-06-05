---
title: "7B-6 — Cost Optimization (Spot Instances, Node Pools, Right-sizing)"
description: Reducing LLM inference costs on Kubernetes — spot/preemptible instances, node pool strategies, right-sizing, and FinOps practices
author: darshan
created: 2026-06-05
tags: [stage-7b, kubernetes, cost-optimization, spot-instances, preemptible, finops, node-pool, right-sizing, aws, gcp]
---

# 7B-6 — Cost Optimization (Spot Instances, Node Pools, Right-sizing)

**Module:** stage7b/cost-optimization-spot-instances.md  
**Goal:** Reduce LLM inference costs — spot instances, node pool strategies, right-sizing, and FinOps practices for GPU workloads.  
**Prerequisites:** stage7b/helm-charts-gitops.md

---

## 1. The GPU Cost Problem

GPU instances are expensive:

```
┌─────────────────────────────────────────────────────────────┐
│ GPU INSTANCE COSTS (approximate, us-east-1)                 │
│                                                             │
│  ┌──────────────────┬────────────┬───────────────────┐   │
│  │ Instance         │ On-Demand │ Spot (70% off)     │   │
│  ├──────────────────┼────────────┼───────────────────┤   │
│  │ A100 1x80GB     │ $3.67/hr  │ ~$1.10/hr         │   │
│  │ A100 4x80GB     │ $14.69/hr │ ~$4.40/hr         │   │
│  │ A10G 1x24GB     │ $1.24/hr  │ ~$0.37/hr         │   │
│  │ T4 1x16GB       │ $0.35/hr  │ ~$0.10/hr         │   │
│  └──────────────────┴────────────┴───────────────────┘   │
│                                                             │
│  Monthly costs for 4×A100 (on-demand):                     │
│  → $14.69 × 24 × 30 = $10,577/month                       │
│  → With spot: ~$3,170/month (70% savings)                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Spot/Preemptible Instances

Spot instances are 70-90% cheaper but can be interrupted with 30-120 seconds warning.

```yaml
# Spot instance node pool (GKE)
apiVersion: container.cnrm.cloud.google.com/v1beta1
kind: ContainerNodePool
metadata:
  name: gpu-spot-pool
  namespace: llm-serving
spec:
  clusterRef:
    name: llm-cluster
  location: us-central1
  nodeSpec:
    - spots: true  # Spot instances
      machineType: a2-highgpu-1g
      nodeSettings:
        spot: true
      diskSizeGb: 100
      diskType: pd-ssd
      preemptible: true
  autoscaling:
    minNodeCount: 0
    maxNodeCount: 4
  management:
    autoRepair: true
    autoUpgrade: true
  nodeCount: 2
```

```yaml
# Spot instance node pool (EKS with Karpenter)
apiVersion: karpenter.sh/v1alpha5
kind: Provisioner
metadata:
  name: gpu-spot
spec:
  requirements:
    - key: node.kubernetes.io/instance-type
      operator: In
      values:
        - a2-highgpu-1g
        - a2-highgpu-2g
        - a2-highgpu-4g
    - key: topology.kubernetes.io/zone
      operator: NotIn
      values:
        - us-east-1a
    - key: karpenter.sh/capacity-type
      operator: In
      values:
        - spot
  limits:
    resources:
      nvidia.com/gpu: "8"
  provider:
    instanceProfile: KarpenterNodeRole
    subnetId: subnet-xxx
    securityGroupIds:
      - sg-xxx
  ttlSecondsAfterEmpty: 120  # Scale to 0 when idle
```

```yaml
# Spot instance node pool (EKS with node groups)
apiVersion: eksctl.io/v1alpha5
kind: ClusterConfig
metadata:
  name: llm-cluster
  region: us-east-1
managedNodeGroups:
  - name: gpu-spot
    instanceType: a2-highgpu-1g
    spot: true
    minSize: 0
    maxSize: 4
    desiredCapacity: 2
    volumeSize: 100
    volumeType: gp3
    preBootstrapCommands:
      - nvidia-smi
```

---

## 3. Node Pools Strategy

Separate node pools for different workloads:

```
┌─────────────────────────────────────────────────────────────┐
│ NODE POOL ARCHITECTURE                                     │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ On-Demand Pool (production, latency-sensitive)       │   │
│  │ a2-highgpu-4g × 2 nodes                             │   │
│  │ → LLM inference serving active traffic             │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Spot Pool (batch, fault-tolerant)                    │   │
│  │ a2-highgpu-4g × 4 nodes (spot)                     │   │
│  │ → Fine-tuning jobs, batch inference                │   │
│  │ → Interruption tolerant                             │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ CPU Pool (management, tooling)                      │   │
│  │ m6i.xlarge × 3 nodes                               │   │
│  │ → CI/CD runners, monitoring, logging               │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# NodeSelector for different workloads
# Inference pod — use on-demand
spec:
  nodeSelector:
    node-pool: gpu-on-demand
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule

# Training pod — use spot (if interruption acceptable)
spec:
  nodeSelector:
    node-pool: gpu-spot
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
    - key: node.kubernetes.io/unreachable
      operator: Exists
      effect: NoExecute
      tolerationSeconds: 120
```

---

## 4. Right-Sizing GPU Workloads

Right-sizing = match pod resources to actual usage (not peak).

```bash
# Check actual GPU utilization
kubectl exec -it vllm-pod -- nvidia-smi

# Or use DCGM exporter + Prometheus
kubectl get pods -n monitoring -l app=dcgm-exporter
```

```yaml
# Vertical Pod Autoscaler (VPA) — analyze and recommend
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
    updateMode: "Off"  # Recommendations only
  resourcePolicy:
    containerPolicies:
      - containerName: vllm
        minAllowed:
          nvidia.com/gpu: 1
        maxAllowed:
          nvidia.com/gpu: 4
```

```python
# Analyze vLLM resource usage
# Use kubectl top or Prometheus to find actual usage
"""
Common over-provisioning patterns:
- Request 64GB memory, use 20GB
- Request 8 CPUs, use 2
- Request 2 GPUs, use 1 (when TP=1 is enough)

Right-sizing approach:
1. Run VPA in "Off" mode for 1 week
2. Review recommendations
3. Adjust resource requests
4. Monitor for OOM/throttling
"""
```

---

## 5. Cluster Autoscaler + Spot Integration

```yaml
# Cluster Autoscaler for EKS
apiVersion: autoscaling.cnrm.cloud.google.com/v1beta1
kind: ContainerCluster
metadata:
  name: llm-cluster
spec:
  location: us-central1
  autoscaling:
    enableNodeAutoprovisioning: true
    autoscalingProfile: OPTIMIZE_UTILIZATION
    autoscaling:
      - resourceType: nvidia.com/gpu
        minimum: 0
        maximum: 16
  nodeAutoProvisioning:
    enabled: true
    maxNodeProvisionTime: 10m
```

```yaml
# Karpenter — scale to zero when idle
apiVersion: karpenter.sh/v1alpha5
kind: Provisioner
metadata:
  name: gpu-on-demand
spec:
  requirements:
    - key: karpenter.sh/capacity-type
      operator: In
      values:
        - on-demand
    - key: node.kubernetes.io/instance-type
      operator: In
      values:
        - a2-highgpu-1g
  limits:
    resources:
      nvidia.com/gpu: "4"
  ttlSecondsAfterIdle: 300  # Scale to 0 after 5 min idle
```

---

## 6. FinOps for GPU Workloads

```
┌─────────────────────────────────────────────────────────────┐
│ GPU FINOPS PRACTICES                                        │
│                                                             │
│  1. TAG EVERYTHING                                         │
│     → Team, project, environment, model                    │
│     → Required for chargeback                               │
│                                                             │
│  2. MONITOR BY TAG                                         │
│     → CloudWatch / Stackdriver tags                        │
│     → Create cost allocation reports                       │
│                                                             │
│  3. SET BUDGETS AND ALERTS                                 │
│     → Budget per team per month                           │
│     → Alert at 50%, 80%, 100%                            │
│                                                             │
│  4. SCHEDULE NON-PRODUCTION                                │
│     → Scale to 0 nights/weekends                           │
│     → Development pools = spot only                       │
│                                                             │
│  5. RIGHT-SIZE CONTINUOUSLY                               │
│     → Weekly review of VPA recommendations                │
│     → Monthly review of node utilization                  │
│                                                             │
│  6. RESERVED CAPACITY FOR PRODUCTION                       │
│     → 30% on-demand for baseline, 70% spot               │
│     → Production SLOs require reserved capacity           │
└─────────────────────────────────────────────────────────────┘
```

```yaml
# Cost allocation with namespace labels
apiVersion: v1
kind: Namespace
metadata:
  name: llm-serving
  labels:
    team: platform
    environment: production
    cost-center: llm-inference
---
# Budget alert with CloudWatch (AWS)
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: gpu-budget-alert
  namespace: llm-serving
spec:
  groups:
    - name: finops
      rules:
        - alert: GPUCostBudget50Percent
          expr: |
            sum(kube_namespace_labels{label_cost_center="llm-inference"})
            *
            cloudwatch_cost{metric_name="Usage"} > 0.5 * 10000
          labels:
            severity: warning
          annotations:
            summary: "LLM inference at 50% of monthly budget"

        - alert: GPUCostBudget80Percent
          expr: |
            sum(kube_namespace_labels{label_cost_center="llm-inference"})
            *
            cloudwatch_cost{metric_name="Usage"} > 0.8 * 10000
          labels:
            severity: critical
          annotations:
            summary: "LLM inference at 80% of monthly budget"
```

---

## Exercises

### Exercise 1: Spot + On-Demand Architecture

Design a node pool strategy with: (1) on-demand for production inference, (2) spot for batch/training, (3) CPU for tooling. Implement with Karpenter or EKS node groups.

### Exercise 2: VPA Right-Sizing

Run VPA in recommendation mode for 1 week. Collect recommendations and adjust pod resource requests. Measure the change in node utilization.

### Exercise 3: FinOps Dashboard

Build a cost dashboard showing: (1) cost by namespace/team, (2) cost by instance type, (3) cost trend over time, (4) budget vs actual.

---

## Next Step

This completes **Stage 7B — LLM Inference on Kubernetes**. Combined with **Stage 7A — vLLM Deep Dive**, Stage 7 now provides comprehensive coverage of LLM serving from vLLM internals to Kubernetes production deployment.
