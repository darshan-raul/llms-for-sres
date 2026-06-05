---
title: "9D — Incident Response for AI Failures"
description: Incident response procedures for AI/LLM failures — diagnosing hallucinations, prompt injections, and quality regressions
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, incident-response, debugging, hallucinations, on-call, sre, runbook]
---

# 9D — Incident Response for AI Failures

**Module:** stage9/incident-response-ai-failures.md  
**Goal:** Respond to AI-specific incidents — hallucinations, prompt injection attacks, quality regressions, and model failures.  
**Prerequisites:** stage9/observability-stack-llm.md

---

## 1. AI Incidents Are Different

Traditional incidents: a service is down, you restart it.

AI incidents: the service is up but giving wrong answers.

```
┌─────────────────────────────────────────────────────────────┐
│ AI INCIDENT TYPES                                         │
│                                                             │
│  1. HALLUCINATION SPIKE                                   │
│     Model starts making up facts.                          │
│     → Hard to detect — service is responding              │
│     → Need eval metrics to catch it                        │
│                                                             │
│  2. PROMPT INJECTION ATTACK                                │
│     Attacker tricks model into ignoring instructions.      │
│     → Security incident                                   │
│     → Need input filtering and monitoring                  │
│                                                             │
│  3. QUALITY REGRESSION                                    │
│     New model version performs worse.                       │
│     → Need rollback procedures                             │
│     → Need baseline comparison                             │
│                                                             │
│  4. DATA POISONING                                        │
│     RAG retrieval returns malicious content.                │
│     → Need to trace and filter retrieved content           │
│                                                             │
│  5. CAPACITY / RATE LIMIT DEGRADATION                     │
│     Users getting rate-limited, service degraded.          │
│     → Standard capacity response                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Incident Response Playbook

```
┌─────────────────────────────────────────────────────────────┐
│ AI INCIDENT RESPONSE PLAYBOOK                               │
│                                                             │
│  STEP 1: DETECT                                            │
│  → Alert fires (quality regression, error rate spike)      │
│  → User reports bad answers                                │
│  → On-call engineer acknowledges                           │
│                                                             │
│  STEP 2: ASSESS                                            │
│  → Is this a hallucination issue?                         │
│  → Is this an injection attack?                            │
│  → Is this a capacity issue?                               │
│  → What percentage of requests are affected?              │
│                                                             │
│  STEP 3: CONTAIN                                            │
│  → If injection: enable strict input filtering            │
│  → If quality: switch to fallback model                    │
│  → If capacity: enable rate limiting                       │
│                                                             │
│  STEP 4: INVESTIGATE                                        │
│  → Pull traces for affected requests                       │
│  → Check eval metrics timeline                            │
│  → Check model version and prompt version                 │
│  → Check for data pipeline changes                        │
│                                                             │
│  STEP 5: RESOLVE                                            │
│  → Roll back model/prompt if needed                       │
│  → Deploy fix                                             │
│  → Verify with eval suite                                 │
│                                                             │
│  STEP 6: POSTMORTEM                                        │
│  → Document root cause                                   │
│  → Identify detection gap                                 │
│  → Add monitoring / improve eval                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Hallucination Incident

```python
# Incident: Hallucination spike detected
# MTTD: 15 minutes (from automated eval)
# MTTR target: 30 minutes

class HallucinationIncident:
    def __init__(self, eval_service, model_registry, rollback_manager):
        self.eval = eval_service
        self.registry = model_registry
        self.rollback = rollback_manager

    def handle(self, incident_start: datetime):
        """
        Handle a hallucination spike incident.
        """
        # 1. Assess scope
        affected_requests = self.get_affected_requests(incident_start)
        hallucination_rate = self.calculate_rate(affected_requests)

        print(f"Hallucination incident detected")
        print(f"  Affected requests: {len(affected_requests)}")
        print(f"  Hallucination rate: {hallucination_rate:.2%}")

        # 2. Check if it's a model version issue
        current_model = self.registry.get_production_version()
        recent_evals = self.eval.get_recent_results(current_model)

        if recent_evals["hallucination_rate"] > 0.05:
            print(f"Model {current_model} has elevated hallucination rate")
            print(f"  Rolling back to previous stable version...")

            # 3. Rollback to previous version
            result = self.rollback.rollback_to_last_stable(
                reason=f"Hallucination spike: {hallucination_rate:.2%}"
            )

            print(f"  Rolled back to: {result['rolled_back_to']}")
            print(f"  Eval results: {result['eval_results']}")

        # 4. Enable stricter hallucination detection
        self.enable_strict_hallucination_filter()

        # 5. Notify
        self.notify_incident_team(
            title="Hallucination incident resolved",
            details=f"Rolled back to stable version. Monitoring for recurrence."
        )

    def get_affected_requests(self, since: datetime) -> list[dict]:
        """Get requests with detected hallucinations since timestamp."""
        return list(traces_db.query({
            "type": "llm_response",
            "flags": {"hallucination_detected": True},
            "timestamp": {"$gte": since}
        }))
```

---

## 4. Prompt Injection Incident

```python
# Incident: Prompt injection attack detected
# Security incident — escalate immediately

class PromptInjectionIncident:
    def handle(self, attack_request: dict):
        """
        Handle a prompt injection attack.
        """
        # 1.立即遏制 — enable strict input filtering
        self.enable_strict_input_filtering()

        # 2. Collect evidence
        evidence = {
            "request_id": attack_request["id"],
            "user_id": attack_request["user_id"],
            "input_text": attack_request["input"],
            "timestamp": attack_request["timestamp"],
            "attack_pattern": self.identify_attack_pattern(attack_request["input"]),
        }

        # 3. Block user
        if attack_request["user_id"]:
            self.block_user(attack_request["user_id"], reason="prompt_injection_attack")

        # 4. Log to security audit
        self.log_security_incident(evidence)

        # 5. Alert security team
        self.alert_security_team(
            severity="critical",
            title="Prompt injection attack detected",
            details=evidence
        )

        # 6. Check for successful injections (was response manipulated?)
        response_manipulated = self.check_response_manipulation(attack_request["request_id"])

        if response_manipulated:
            self.alert_security_team(
                severity="critical",
                title="Prompt injection SUCCEEDED — response was manipulated",
                details=evidence
            )

    def identify_attack_pattern(self, text: str) -> str:
        """Identify the type of prompt injection."""
        text_lower = text.lower()

        if "ignore" in text_lower and "instruction" in text_lower:
            return "instruction_override"
        elif "system" in text_lower and ":" in text:
            return "role_confusion"
        elif any(p in text_lower for p in ["<|", "|>", "[system]"]):
            return "prompt_leak_attempt"
        else:
            return "unknown"
```

---

## 5. Quality Regression Incident

```python
# Incident: Quality eval shows regression
# Compare to baseline, decide on action

class QualityRegressionIncident:
    def handle(self, current_model: str, baseline_model: str):
        """
        Handle a quality regression detected by eval.
        """
        # 1. Compare to baseline
        current_metrics = self.eval.run(current_model)
        baseline_metrics = self.eval.run(baseline_model)

        print(f"Quality comparison:")
        print(f"  Current: {current_model}")
        print(f"  Baseline: {baseline_model}")
        print(f"  Pass rate: {baseline_metrics['pass_rate']:.1%} → {current_metrics['pass_rate']:.1%}")
        print(f"  Hallucination: {baseline_metrics['hallucination_rate']:.2%} → {current_metrics['hallucination_rate']:.2%}")

        regression = current_metrics["pass_rate"] < baseline_metrics["pass_rate"] * 0.95

        if not regression:
            print("  No significant regression detected — continuing monitoring")
            return

        # 2. Determine severity
        severity = "high" if current_metrics["pass_rate"] < baseline_metrics["pass_rate"] * 0.85 else "medium"

        # 3. Decision: rollback or investigate
        if severity == "high":
            print(f"  Severity HIGH — initiating rollback")
            self.rollback.rollback_to_version(baseline_model, reason="Quality regression")
        else:
            print(f"  Severity medium — investigating before action")
            self.investigate_regression(current_model)
```

---

## 6. Post-Incident Review

```python
POSTMORTEM_TEMPLATE = """
# AI Incident Postmortem: {incident_id}

## Summary
{one paragraph summary of what happened}

## Timeline
- {timestamp}: Alert fired
- {timestamp}: Engineer acknowledged
- {timestamp}: Root cause identified
- {timestamp}: Mitigation applied
- {timestamp}: Incident resolved

## Root Cause
{what caused the incident}

## Detection Gap
{why wasn't this caught earlier? what monitoring was missing?}

## Impact
- Affected {n} requests
- Duration: {duration}
- User impact: {description}

## Action Items
- [ ] {specific action to prevent recurrence}
- [ ] {specific action to improve detection}
- [ ] {specific action to improve response}
"""
```

---

## Exercises

### Exercise 1: Hallucination Runbook

Write a runbook for a hallucination spike incident. Include detection, assessment, containment, and resolution steps.

### Exercise 2: Injection Response

Design a response procedure for a prompt injection attack that succeeded (response was manipulated).

### Exercise 3: Postmortem Analysis

Review an AI incident postmortem. What detection gaps could be closed with better observability?

---

## Next Step

Continue to [slos-error-budgets-alerting.md](./slos-error-budgets-alerting.md) — defining SLOs, error budgets, and alerting for LLM systems.
