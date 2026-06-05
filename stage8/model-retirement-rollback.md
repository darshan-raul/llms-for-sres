---
title: "8G — Model Retirement and Rollback"
description: Managing model end-of-life — retirement procedures, rollback plans, data archival, and deprecation communication
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, model-retirement, rollback, deprecation, lifecycle, archival]
---

# 8G — Model Retirement and Rollback

**Module:** stage8/model-retirement-rollback.md  
**Goal:** Manage the model lifecycle end-to-end — retirement, rollback, archival, and deprecation.  
**Prerequisites:** stage8/automated-evaluation-frameworks.md

---

## 1. Why Model Retirement Matters

Models don't live forever:

```
┌─────────────────────────────────────────────────────────────┐
│ MODEL LIFECYCLE                                            │
│                                                             │
│  EXPERIMENT → STAGING → PRODUCTION → DEPRECATED → ARCHIVED │
│                                                             │
│  Reasons for retirement:                                   │
│  → New base model is significantly better                  │
│  → Quality regression detected                            │
│  → Security vulnerability discovered                      │
│  → License change (model no longer allowed)               │
│  → Cost optimization (older model cheaper/slower)         │
│  → Data drift (model no longer relevant)                  │
└─────────────────────────────────────────────────────────────┘
```

Without a retirement process, old models accumulate and become liabilities.

---

## 2. Retirement Criteria

```python
RETIREMENT_CRITERIA = {
    "quality_threshold": {
        "metric": "hallucination_rate",
        "max_value": 0.08,  # Retire if hallucination exceeds 8%
    },
    "cost_threshold": {
        "metric": "cost_per_1k_tokens",
        "relative_increase": 2.0,  # Retire if 2x cost of newer model
    },
    "age_threshold": {
        "max_days_in_production": 180,  # Retire after 6 months
 },
    "support_threshold": {
        "model_eol_announced": True,  # Retire when vendor announces EOL
    },
}

def should_retire_model(model_version: str, current_metrics: dict) -> tuple[bool, str]:
    """
    Check if a model should be retired.
    """
    for criterion_name, criterion in RETIREMENT_CRITERIA.items():
        if criterion_name == "quality_threshold":
            if current_metrics["hallucination_rate"] > criterion["max_value"]:
                return True, f"Quality threshold exceeded: {current_metrics['hallucination_rate']}"

        elif criterion_name == "age_threshold":
            days_in_prod = current_metrics["days_in_production"]
            if days_in_prod > criterion["max_days_in_production"]:
                return True, f"Age threshold exceeded: {days_in_prod} days"

    return False, ""
```

---

## 3. Rollback Procedures

```python
class RollbackManager:
    """
    Manage model rollback with full audit trail.
    """
    def __init__(self, registry, eval_suite):
        self.registry = registry
        self.eval_suite = eval_suite

    def rollback_to_version(self, target_version: str, reason: str) -> dict:
        """
        Rollback to a specific model version.
        """
        #1. Verify target version exists and is stable
        target = self.registry.get_version(target_version)
        if not target:
            raise ValueError(f"Version {target_version} not found")
        if target.status == "archived":
            raise ValueError(f"Version {target_version} is archived, cannot rollback")

        # 2. Run eval on target version
        eval_results = self.eval_suite.run(target_version)

        # 3. Log rollback decision
        audit_log.append({
            "action": "rollback",
            "from_version": self.registry.get_production_version(),
            "to_version": target_version,
            "reason": reason,
            "eval_results": eval_results,
            "timestamp": datetime.now().isoformat(),
        })

        # 4. Update production pointer
        self.registry.promote_to_production(target_version)

        # 5. Update routing
        self.update_routing(target_version)

        return {
            "status": "success",
            "rolled_back_to": target_version,
            "eval_results": eval_results,
        }

    def rollback_to_last_stable(self, reason: str) -> dict:
        """
        Rollback to the last stable production version.
        """
        history = self.registry.get_production_history()
        # Find last version that was in production and passed all gates
        for version in reversed(history):
            if version.status == "production" and version.eval_passed:
                return self.rollback_to_version(version.version, reason)

        raise ValueError("No stable version found to rollback to")
```

---

## 4. Graceful Deprecation

```python
class ModelDeprecationManager:
    """
    Manage model deprecation with user communication.
    """
    def __init__(self, registry, notification_service):
        self.registry = registry
        self.notifications = notification_service

    def deprecate_with_notice(self, model_version: str, eol_date: datetime, migration_guide: str):
        """
        Deprecate a model with a migration path.
        """
        #1. Mark as deprecated
        model = self.registry.get_version(model_version)
        model.status = "deprecated"
        model.eol_date = eol_date
        model.migration_guide = migration_guide
        self.registry.save(model)

        # 2. Send notifications
        self.notifications.send(
            to="all-users",
            subject=f"Model Deprecation Notice: {model_version}",
            body=f"""The model version {model_version} will be deprecated on {eol_date}.

Please migrate to the latest version by following this guide:
{migration_guide}

If you don't migrate by {eol_date}, your requests will automatically route to the new model."""
        )

        # 3. Set up automatic migration
        self.setup_auto_migration(model_version, eol_date)

    def setup_auto_migration(self, old_version: str, eol_date: datetime):
        """
        Set up automatic routing migration on the deprecation date.
        """
        # Schedule the migration
        schedule_job(
            run_at=eol_date,
            job=auto_migrate_traffic,
            args=(old_version,),
        )
```

---

## 5. Model Archival

```python
class ModelArchivalManager:
    """
    Archive old models while preserving rollback capability.
    """
    def __init__(self, storage, registry):
        self.storage = storage
        self.registry = registry

    def archive(self, model_version: str, archive_reason: str):
        """
        Archive a model for long-term storage.
        """
        #1. Move artifacts to cold storage
        artifacts = self.registry.get_artifacts(model_version)
        for artifact in artifacts:
            self.storage.move_to_archive(
                source=artifact["path"],
                dest=f"archive/{model_version}/{artifact['name']}",
            )

        # 2. Update registry status
        model = self.registry.get_version(model_version)
        model.status = "archived"
        model.archive_reason = archive_reason
        model.archived_at = datetime.now()
        self.registry.save(model)

        # 3. Keep metadata accessible
        self.registry.archive_metadata(model_version)

 # 4. Clean up expensive resources
        self.cleanup_resources(model_version)

    def restore(self, model_version: str) -> dict:
        """
        Restore an archived model for rollback.
        """
        # 1. Restore from archive
        artifacts = self.storage.restore_from_archive(model_version)

        # 2. Update registry
        model = self.registry.get_version(model_version)
        model.status = "archived"  # Still archived, just accessible
        self.registry.save(model)

        return {
            "status": "restored",
            "version": model_version,
            "artifacts": artifacts,
        }
```

---

## 6. Retirement Runbook

```
┌─────────────────────────────────────────────────────────────┐
│ MODEL RETIREMENT RUNBOOK                                    │
│                                                             │
│  TRIGGER: Quality regression / EOL notice / Cost decision  │
│                                                             │
│  STEP 1: Verify retirement criteria met │
│  → Check metrics against thresholds                       │
│  → Document reason for retirement │
│                                                             │
│  STEP 2: Identify migration target                        │
│  → Latest stable version that passes all gates           │
│  → Document migration path for users                      │
│                                                             │
│  STEP 3: Communicate deprecation                          │
│  → Send notice to all users with migration guide         │
│  → Update documentation │
│  → Set EOL date (typically 30-90 days)                  │
│                                                             │
│  STEP 4: Run parallel deployment │
│  → Deploy new model alongside old                        │
│  → Monitor for24-48 hours                               │
│                                                             │
│  STEP 5: Traffic migration │
│  → Shift10% → 25% → 50% → 100% to new model            │
│  → Monitor metrics at each step                          │
│                                                             │
│  STEP 6: Archive old model                                │
│  → Move to cold storage │
│  → Keep metadata for audit │
│  → Clean up expensive resources                         │
│                                                             │
│  STEP 7: Post-retirement monitoring                       │
│  → Monitor for 7 days                                    │
│  → Watch for any rollback requests                       │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Retirement Criteria

Define retirement criteria for a production LLM model. What metrics trigger retirement? What thresholds?

### Exercise 2: Rollback Automation

Build automated rollback that triggers when production metrics degrade beyond thresholds.

### Exercise 3: Deprecation Communication

Write a deprecation notice for an old model version. What information do users need to migrate successfully?

---

## Next Step

Stage 8 complete. Move to [stage9/README.md](../stage9/README.md) — Operations& Reliability.
