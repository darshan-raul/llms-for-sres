---
title: "8D — Prompt Versioning and A/B Testing"
description: Systematic prompt improvement — prompt registries, versioning, A/B testing, and the prompt development lifecycle
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, prompt-engineering, prompt-registry, prompt-versioning, ab-testing]
---

# 8D — Prompt Versioning and A/B Testing

**Module:** stage8/prompt-versioning-ab-testing.md  
**Goal:** Systematically improve prompts — version control, A/B testing, and gradual rollout.  
**Prerequisites:** stage8/finetuning-pipelines-orchestration.md

---

## 1. Prompts Are Code

Prompts change model behavior. They should be versioned like code:

```
┌─────────────────────────────────────────────────────────────┐
│ PROMPT VERSIONING PROBLEM                                   │
│                                                             │
│  v1: "Explain Kubernetes PodDisruptionBudget."            │
│  v2: "You are a K8s SRE. Explain PDBs clearly."          │
│  v3: "Explain PDBs with kubectl examples." │
│                                                             │
│  Without versioning:                                       │
│  → Which version is in production?                        │
│  → What changed between v2 and v3? │
│  → Which version performs better?                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Prompt Registry

```python
from dataclasses import dataclass
from datetime import datetime
import hashlib

@dataclass
class PromptVersion:
    prompt_id: str
    version: str
    content: str
    hash: str
    variables: list[str]       # Template variables: {query}, {context}
    created_at: datetime
    created_by: str
    eval_results: dict # Performance on eval suite
    status: str               # draft, staging, production, archived

    @classmethod
    def create(cls, prompt_id: str, content: str, variables: list[str]):
        return cls(
            prompt_id=prompt_id,
            version=cls._next_version(prompt_id),
            content=content,
            hash=hashlib.sha256(content.encode()).hexdigest()[:12],
            variables=variables,
            created_at=datetime.now(),
            created_by="darshan",
            eval_results={},
            status="draft"
        )

    @classmethod
    def _next_version(cls, prompt_id: str) -> str:
        # Query registry for latest version
        latest = cls._get_latest(prompt_id)
        if latest:
            parts = latest.version.split(".")
            return f"{parts[0]}.{int(parts[1]) + 1}"
        return "1.0"
```

```python
class PromptRegistry:
    """
    Central prompt storage with versioning.
    """
    def __init__(self, storage_backend):
        self.storage = storage_backend

    def save(self, prompt: PromptVersion):
        """Save a new prompt version."""
        self.storage.put(f"prompts/{prompt.prompt_id}/{prompt.version}", prompt)

    def get(self, prompt_id: str, version: str = None) -> PromptVersion:
        """Get a specific version or latest."""
        if version is None:
            version = self._get_latest_version(prompt_id)
        return self.storage.get(f"prompts/{prompt_id}/{version}")

    def list_versions(self, prompt_id: str) -> list[PromptVersion]:
        """List all versions of a prompt."""
        return self.storage.list(f"prompts/{prompt_id}/")

    def promote(self, prompt_id: str, version: str):
        """Promote a prompt to production."""
        prompt = self.get(prompt_id, version)
        prompt.status = "production"
        self.save(prompt)
```

---

## 3. Prompt Templates

```python
from string import Template

class PromptTemplate:
    """
    Templated prompts with variable substitution.
    """
    def __init__(self, template: str):
        self.template = Template(template)
        self.variables = self._extract_variables(template)

    def render(self, **kwargs) -> str:
        """Render template with variables."""
        missing = set(self.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing template variables: {missing}")
        return self.template.safe_substitute(**kwargs)

    def _extract_variables(self, template: str) -> list[str]:
        """Extract $variable names from template."""
        import re
        return re.findall(r'\$\{(\w+)\}', template)


# Example templates
SYSTEM_PROMPT_TEMPLATE = PromptTemplate("""You are a ${role} assistant.
Your task: ${task_description}

Guidelines:
${guidelines}

If you don't know, say so. Don't make up information.""")

USER_PROMPT_TEMPLATE = PromptTemplate("""Context:
${context}

Question: ${question}

Answer based on the context. Cite your sources.""")

# Usage
system_prompt = SYSTEM_PROMPT_TEMPLATE.render(
    role="Kubernetes SRE",
    task_description="Explain cluster concepts",
    guidelines="- Be concise\n- Use kubectl examples when relevant"
)
```

---

## 4. A/B Testing Prompts

```python
class PromptABTest:
    """
    A/B test two prompt versions.
    """
    def __init__(self, llm_client, eval_suite):
        self.llm = llm_client
        self.eval = eval_suite

    def run(self, prompt_a: str, prompt_b: str, test_queries: list[str]) -> dict:
        """
        Run A/B test comparing two prompts.
        """
        results_a = []
        results_b = []

        for query in test_queries:
            # Alternate between versions
            response_a = self.llm.chat(prompt_a, query)
            response_b = self.llm.chat(prompt_b, query)

            # Score each response
            score_a = self.eval.score(response_a, query)
            score_b = self.eval.score(response_b, query)

            results_a.append(score_a)
            results_b.append(score_b)

        return {
            "prompt_a": {
                "mean_score": statistics.mean(results_a),
                "std_score": statistics.stdev(results_a),
                "n": len(results_a),
            },
            "prompt_b": {
                "mean_score": statistics.mean(results_b),
                "std_score": statistics.stdev(results_b),
                "n": len(results_b),
            },
            "winner": "a" if statistics.mean(results_a) > statistics.mean(results_b) else "b",
            "confidence": self._compute_confidence(results_a, results_b),
        }

    def _compute_confidence(self, results_a: list, results_b: list) -> float:
        """Compute statistical confidence (simple t-test)."""
        import scipy.stats as stats
        t_stat, p_value = stats.ttest_ind(results_a, results_b)
        return 1 - p_value
```

---

## 5. Gradual Prompt Rollout

```python
class PromptRolloutManager:
    """
    Gradually roll out prompt changes with traffic splitting.
    """
    def __init__(self, registry: PromptRegistry):
        self.registry = registry
        self.routing = TrafficRouter()

    def rollout(self, prompt_id: str, new_version: str, strategy: str = "canary"):
        """
        Roll out a new prompt version.
        """
        if strategy == "canary":
            self._canary_rollout(prompt_id, new_version)
        elif strategy == "shadow":
            self._shadow_rollout(prompt_id, new_version)
        elif strategy == "full":
            self._full_rollout(prompt_id, new_version)

    def _canary_rollout(self, prompt_id: str, new_version: str, steps: list = None):
        """
        Gradual canary: 5% → 25% → 50% → 100%
        """
        if steps is None:
            steps = [0.05, 0.25, 0.50, 1.0]

        for traffic_pct in steps:
            self.routing.set_traffic(prompt_id, new_version, traffic_pct)
            logger.info(f"Prompt {prompt_id} v{new_version} at {traffic_pct*100}% traffic")

            # Observe for 24 hours
            time.sleep(86400)

            # Check metrics
            metrics = self.get_metrics(prompt_id, new_version)
            if metrics["error_rate"] > 0.05:
                logger.error(f"Error rate spike at {traffic_pct}, rolling back")
                self.rollback(prompt_id)
                return

 def rollback(self, prompt_id: str):
        """Rollback to previous version."""
        prev_version = self.registry.get_previous_production(prompt_id)
        self.routing.set_traffic(prompt_id, prev_version, 1.0)
        logger.info(f"Rolled back {prompt_id} to v{prev_version}")
```

---

## 6. Prompt Development Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│ PROMPT DEVELOPMENT LIFECYCLE                                │
│                                                             │
│  1. DRAFT → Write prompt, test locally │
│  2. EVAL → Run against eval suite, measure quality │
│  3. STAGING → Deploy to staging, test with real traffic   │
│  4. CANARY → Roll out to 5% traffic, measure │
│  5. FULL → Roll out to 100%, monitor │
│  6. MONITOR → Track metrics, watch for degradation        │
│  7. ITERATE → Back to step 1 with improvements │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Prompt Registry

Build a prompt registry that stores all versions with metadata, eval results, and promotion history.

### Exercise 2: A/B Test Implementation

Implement an A/B test for two system prompts. Run it on 100 test queries and report statistical significance.

### Exercise 3: Gradual Rollout

Build a gradual rollout system that increases traffic from 5% to 100% over 48 hours, with automatic rollback on error rate spike.

---

## Next Step

Continue to [cicd-for-ai-quality-gates.md](./cicd-for-ai-quality-gates.md) — CI/CD pipelines for AI with automated quality gates.
