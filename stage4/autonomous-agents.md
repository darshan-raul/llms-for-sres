---
title: "4E — Autonomous Agents"
description: Fully autonomous agents, autonomy levels, human-in-the-loop, and safety constraints
author: darshan
created: 2026-06-05
tags: [stage-4, agents, autonomous, autonomy-levels, human-in-the-loop, safety-constraints, self-correcting]
---

# 4E — Autonomous Agents

**Module:** stage4/autonomous-agents.md  
**Goal:** Build agents that act autonomously in the real world — with appropriate constraints and safety guardrails.  
**Prerequisites:** stage4/memory-in-agents.md

---

## 1. What Is an Autonomous Agent?

An autonomous agent takes actions in the world without waiting for human confirmation at every step:

```
┌─────────────────────────────────────────────────────────────┐
│ AUTONOMY SPECTRUM                                           │
│                                                             │
│  Fully Manual ←─────────────────────────────────→ Fully Auto │
│       ↓                                                    │
│  Tool Use    →  Human Approves  →  Human-in-Loop  →  Auto │
│  Agent         Each Action        Checkpoints        Only   │
│                                                             │
│  Example:      Example:            Example:          Example:│
│  RAG system    Code review         CI/CD pipeline    Backup  │
│  (retrieval   agent asks          agent auto-fixes  agent  │
│   only)        human before        if tests fail     runs on │
│                merging                                schedule│
└─────────────────────────────────────────────────────────────┘
```

The right autonomy level depends on: action risk, reversibility, and trust in the agent.

---

## 2. Autonomy Levels

Define autonomy levels explicitly so you know what the agent can do without asking:

```python
class AutonomyLevel(Enum):
    # Level 0: No autonomy — just provide information
    INFO_ONLY = 0

    # Level 1: Suggest — propose actions, human decides
    SUGGEST = 1

    # Level 2: Approve — suggest + execute after human approves
    APPROVE = 2

    # Level 3: Auto-First — execute, then notify human
    AUTO_NOTIFY = 3

    # Level 4: Full Auto — execute without notification
    FULL_AUTO = 4

# Tool definitions with autonomy levels
TOOLS = [
    {
        "name": "get_pod_status",
        "autonomy": AutonomyLevel.INFO_ONLY,  # Safe, read-only
        "description": "Read-only pod status check"
    },
    {
        "name": "get_pod_logs",
        "autonomy": AutonomyLevel.INFO_ONLY,
        "description": "Read-only log retrieval"
    },
    {
        "name": "kubectl_scale_deployment",
        "autonomy": AutonomyLevel.APPROVE,  # Needs human approval
        "description": "Scale a deployment. Requires approval before execution."
    },
    {
        "name": "kubectl_rollout_restart",
        "autonomy": AutonomyLevel.APPROVE,
        "description": "Restart a deployment. Requires approval before execution."
    },
    {
        "name": "send_status_slack",
        "autonomy": AutonomyLevel.AUTO_NOTIFY,
        "description": "Send a Slack message. Auto-executes but notifies after."
    },
    {
        "name": "daily_cluster_report",
        "autonomy": AutonomyLevel.FULL_AUTO,
        "description": "Generate and send daily cluster report. Fully automated."
    }
]
```

---

## 3. Human-in-the-Loop Checkpoints

Even with autonomy levels, critical actions need explicit human checkpoints:

```python
def run_with_checkpoint(agent, action, context, user_id):
    """
    Execute an action only after human approval.
    """
    action_plan = agent.plan_action(action, context)

    # Present the plan to human for approval
    checkpoint = {
        "action": action,
        "plan": action_plan,
        "risks": agent.assess_risks(action),
        "rollback": agent.rollback_plan(action)
    }

    # Send to human for approval
    human_response = notify_human_for_approval(user_id, checkpoint)

    if human_response.approved:
        return agent.execute(action, context)
    else:
        return {"status": "rejected", "reason": human_response.reason}
```

**Checkpoint triggers (execute these automatically, ask for these):**

| Action Type | Example | Checkpoint |
|-------------|---------|-----------|
| Destructive | Delete resource, force-pod-deletion | Always ask |
| Scaling | Scale to 0, scale beyond limits | Always ask |
| Config changes | Modify resource limits, change replicas | Always ask |
| External | Send Slack, call webhooks, create tickets | Always ask |
| Read-only | Get logs, get status, describe | Never ask |
| Internal | Reasoning, planning, memory | Never ask |

---

## 4. Safety Constraints

Agents can take destructive or harmful actions. Safety constraints prevent this:

```python
class SafetyConstraints:
    """Hard constraints the agent cannot override."""

    @staticmethod
    def readonly_mode() -> list[Constraint]:
        """Read-only constraints — no modifications allowed."""
        return [
            Constraint(
                name="no_destructive_actions",
                check=lambda action: not any(k in action for k in [
                    "delete", "remove", "drop", "terminate", "kill"
                ]),
                message="Cannot perform destructive actions in read-only mode."
            ),
            Constraint(
                name="no_scale_to_zero",
                check=lambda action: "scale" not in action or "replicas=0" not in action,
                message="Cannot scale production services to zero."
            ),
            Constraint(
                name="namespace_protection",
                check=lambda action: "kube-system" not in action.get("namespace", ""),
                message="Cannot modify kube-system namespace."
            )
        ]

    @staticmethod
    def allow_modifications() -> list[Constraint]:
        """Allow modifications with safeguards."""
        return [
            Constraint(
                name="backup_before_change",
                check=lambda action: action.get("_backup_created") is True,
                message="Must create backup before any modification."
            ),
            Constraint(
                name="staging_first",
                check=lambda action: action.get("_tested_in_staging") is True,
                message="Changes must be tested in staging first."
            ),
            Constraint(
                name="change_window",
                check=lambda action: is_within_change_window(),
                message="Changes can only be made during approved change windows."
            )
        ]
```

**Enforce constraints before tool execution:**

```python
def execute_with_constraints(action: dict, constraints: list[Constraint]) -> dict:
    """Execute action only if all constraints pass."""
    violations = []
    for constraint in constraints:
        if not constraint.check(action):
            violations.append(constraint.message)

    if violations:
        return {
            "status": "blocked",
            "reason": "Safety constraint violations",
            "violations": violations
        }

    return execute_action(action)
```

---

## 5. Rollback and Self-Correction

Autonomous agents will make mistakes. Build rollback capability:

```python
def execute_with_rollback(action: dict, agent) -> dict:
    """
    Execute action, monitor result, rollback if needed.
    """
    # 1. Create checkpoint before action
    checkpoint = agent.create_checkpoint()

    # 2. Execute
    result = agent.execute(action)

    # 3. Evaluate result
    if is_failure(result):
        # Rollback to checkpoint
        rollback_result = agent.rollback(checkpoint)
        return {
            "status": "rolled_back",
            "original_error": result,
            "rollback_result": rollback_result
        }

    return result

def monitor_after_action(action: dict, result: dict, duration_seconds: int = 60):
    """
    After executing an action, monitor for degradation.
    Rollback if metrics worsen.
    """
    baseline = get_current_metrics()

    # Wait for action to take effect
    time.sleep(10)

    # Check metrics
    new_metrics = get_current_metrics()

    if metrics_degraded(baseline, new_metrics):
        # Page human for decision
        notify_human(f"Action {action} caused metric degradation. Rolling back.")
        return rollback(action)

    return {"status": "stable"}
```

---

## 6. The OODA Loop for Autonomous Agents

**OODA (Observe-Orient-Decide-Act)** is a framework for autonomous decision-making:

```
┌─────────────────────────────────────────────────────────────┐
│                      OODA LOOP                              │
│                                                             │
│  OBSERVE: Gather data from tools                            │
│    ↓                                                         │
│  ORIENT: Make sense of the data (reasoning)                 │
│    ↓                                                         │
│  DECIDE: Plan next action                                   │
│    ↓                                                         │
│  ACT: Execute tool call                                      │
│    ↓                                                         │
│  (loop until goal achieved or human intervenes)              │
└─────────────────────────────────────────────────────────────┘
```

```python
def ooda_agent_loop(query: str, tools: list, llm_client, max_loops: int = 20):
    """OODA loop implementation for an autonomous agent."""
    context = {"observations": [], "orientations": [], "decisions": [], "actions": []}

    for loop in range(max_loops):
        # OBSERVE: Gather relevant data
        observations = agent.observe(query, context, tools)
        context["observations"].append(observations)

        # ORIENT: Analyze and understand
        orientation = agent.orient(observations, context)
        context["orientations"].append(orientation)

        # DECIDE: Plan next action or conclude
        decision = agent.decide(query, orientation, context)
        context["decisions"].append(decision)

        if decision["type"] == "done":
            return decision["result"]

        # ACT: Execute
        action_result = agent.act(decision["action"], tools)
        context["actions"].append(action_result)

        # Check for intervention
        if should_human_intervene(context):
            return notify_human_for_input(context)

    return "Max loops exceeded"
```

---

## 7. Realistic Autonomy in Production

Most production agents operate at **Level 2-3** — with checkpoints for high-risk actions:

```
Production Kubernetes Agent (realistic autonomy):
─────────────────────────────────────────────────
Level 1 (Auto):    Get pod status, get logs, get events
Level 2 (Approve): Scale deployments, restart pods, modify ConfigMaps
Level 3 (Auto+Notify): Create incidents in PagerDuty, send Slack alerts
Level 4 (Full):    Generate and email daily reports
```

---

## Exercises

### Exercise 1: Autonomy Level

For each action, what autonomy level would you set?

1. Get the list of pods in the default namespace.
2. Delete all pods in the ci namespace.
3. Send a Slack message to #incidents.
4. Scale the production api-deployment to 20 replicas.
5. Restart the staging frontend deployment.

### Exercise 2: Safety Constraint

A colleague says: "Constraints slow things down. Our agent is smart enough not to make mistakes."

What's the counter-argument?

### Exercise 3: Rollback Design

Design a rollback strategy for an agent that modifies Kubernetes resource limits. What state do you checkpoint before the change?

---

## Next Step

Continue to [agent-evaluation.md](./agent-evaluation.md) — measuring agent reliability, task completion, and safety.
