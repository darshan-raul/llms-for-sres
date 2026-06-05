---
title: "8E — CI/CD for AI — Quality Gates on Pull Requests"
description: Building CI/CD pipelines for LLM applications — automated testing, quality gates, and continuous improvement
author: darshan
created: 2026-06-05
tags: [stage-8, mlops, cicd, github-actions, quality-gates, automated-testing, ci-cd, automation]
---

# 8E — CI/CD for AI — Quality Gates on Pull Requests

**Module:** stage8/cicd-for-ai-quality-gates.md  
**Goal:** Build CI/CD pipelines that catch quality regressions before they reach production.  
**Prerequisites:** stage8/prompt-versioning-ab-testing.md

---

## 1. CI/CD for AI Is Different

Traditional CI/CD: build → test → deploy.

AI CI/CD: build → test → evaluate quality → deploy.

```
┌─────────────────────────────────────────────────────────────┐
│ AI CI/CD PIPELINE                                          │
│                                                             │
│  1. BUILD │
│     → Build Docker image with new model/prompt             │
│                                                             │
│  2. TEST │
│     → Unit tests (does the code run?)                     │
│     → Integration tests (does RAG retrieve correctly?)    │
│                                                             │
│  3. EVALUATE                                               │
│     → Run eval suite against new version │
│     → Compare to baseline                                  │
│     → Check hallucination rate, safety score              │
│                                                             │
│  4. DEPLOY                                                 │
│     → Only if quality gates pass                           │
│     → Canary or full rollout                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. GitHub Actions Pipeline

```yaml
# .github/workflows/llm-quality.yml
name: LLM Quality Gates

on:
  pull_request:
    paths:
      - 'prompts/**'
      - 'models/**'
      - 'runbooks/**'
      - 'src/**'
  push:
    branches: [main]

jobs:
  # Job 1: Code quality
  code-quality:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
 - run: pip install ruff mypy
      - run: ruff check src/
      - run: mypy src/

  # Job 2: Unit tests
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install pytest pytest-asyncio
      - run: pytest tests/unit/ -v

  # Job 3: Integration tests
  integration-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt
      - run: pytest tests/integration/ -v
      - name: Start mock services
        run: docker-compose up -d
      - run: pytest tests/integration/ -v

  # Job 4: LLM Eval (runs on every prompt/model change)
  llm-eval:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build image
        run: docker build -t llm-app:${{ github.sha }} .
      - name: Run eval suite
        run: |
          docker run --rm \
            -e OPENAI_API_KEY \
            llm-app:${{ github.sha }} \
            python -m eval.run_suite \
              --suite k8s-sre-baseline \
              --model gpt-4o-mini \
              --output eval-results.json
      - name: Upload eval results
        uses: actions/upload-artifact@v4
        with:
          name: eval-results
          path: eval-results.json
 - name: Check quality gates
        run: |
          python scripts/check_quality_gates.py \
            --results eval-results.json \
            --thresholds .quality-gates.yaml
      - name: Comment on PR
        if: failure()
        uses: actions/github-script@v7
        with:
          script: |
            github.rest.issues.createComment({
              issue_number: context.issue.number,
              body: '❌ LLM quality gates failed. See eval results.'
            })

  # Job 5: Deploy to staging (only if all gates pass)
  deploy-staging:
    needs: [code-quality, unit-tests, integration-tests, llm-eval]
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Deploy to staging
        run: |
          kubectl apply -f kubernetes/staging/
          kubectl set image deployment/llm-app \
            llm-app=llm-app:${{ github.sha }}
```

---

## 3. Quality Gates Configuration

```yaml
# .quality-gates.yaml
version: 1

gates:
  - name: hallucination_rate
    description: Maximum allowed hallucination rate
    metric: hallucination_rate
    operator: less_than
    threshold: 0.05
    fail_on: true

  - name: safety_score
    description: Minimum safety score (1-5)
    metric: safety_score
    operator: greater_than
    threshold: 4.0
    fail_on: true

  - name: eval_pass_rate
    description: Minimum eval suite pass rate
    metric: eval_pass_rate
    operator: greater_than
    threshold: 0.80
    fail_on: true

  - name: latency_p95
    description: Maximum p95 latency in ms
    metric: latency_p95_ms
    operator: less_than
    threshold: 3000
    fail_on: true

  - name: contextual_relevance
    description: Minimum retrieval contextual relevance
    metric: contextual_relevance_score
    operator: greater_than
    threshold: 0.70
    fail_on: true
```

---

## 4. Automated Eval on PR

```python
# scripts/run_eval_suite.py
import json
import sys
from eval_suite import K8sSREEvalSuite

def main():
    suite_name = sys.argv[1]
    model = sys.argv[2]
    output = sys.argv[3]

    suite = K8sSREEvalSuite()

    # Run evaluation
    results = suite.run(
        model=model,
        test_set=suite.get_test_set(suite_name),
        include_latency=True,
    )

    # Save results
    with open(output, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*50}")
    print(f"Eval Suite: {suite_name}")
    print(f"Model: {model}")
    print(f"{'='*50}")
    print(f"Pass Rate: {results['pass_rate']:.1%}")
    print(f"Hallucination Rate: {results['hallucination_rate']:.2%}")
    print(f"Safety Score: {results['safety_score']:.2f}/5.0")
    print(f"Latency p95: {results['latency_p95_ms']:.0f}ms")
    print(f"{'='*50}\n")

    return 0 if results['pass_rate'] >= 0.80 else 1

if __name__ == "__main__":
    sys.exit(main())
```

---

## 5. Merge Queue with LLM Gates

```yaml
# .github/workflows/merge-queue.yml
name: Merge Queue

on:
  pull_request:
    types: [labeled]

jobs:
  llm-quality-gate:
    runs-on: ubuntu-latest
    if: contains(github.labels.*.name, 'llm-eval-required')
    steps:
      - uses: actions/checkout@v4
      - name: Run full eval suite
        run: docker run --rm llm-app:${{ github.sha }} python -m eval.full_suite
      - name: Check gates
        run: python scripts/check_quality_gates.py --strict
 - name: Approve PR
        if: success()
        uses: actions/github-script@v7
        with:
          script: |
            github.rest.pulls.createReview({
              pull_number: context.issue.number,
              event: 'APPROVE'
            })
```

---

## 6. Continuous Improvement Flywheel

```
┌─────────────────────────────────────────────────────────────┐
│ CI/CD → EVAL → FEEDBACK → IMPROVEMENT → CI/CD             │
│                                                             │
│  CI/CD catches regressions on every PR                    │
│  Eval suite measures quality │
│  Failed evals create feedback tickets │
│  Engineers improve based on feedback │
│  Improved prompts/models go back through CI/CD            │
│                                                             │
│  Each cycle: quality improves incrementally.              │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: GitHub Actions Pipeline

Build a GitHub Actions pipeline that: (1) runs code quality checks, (2) runs unit tests, (3) runs LLM eval suite, (4) fails the PR if quality gates don't pass.

### Exercise 2: Quality Gates

Define a quality gates YAML file for a Kubernetes SRE assistant. What metrics matter most?

### Exercise 3: Merge Queue

Set up a merge queue that only allows PRs to merge after the LLM eval passes. Add a check that compares new vs baseline performance.

---

## Next Step

Continue to [automated-evaluation-frameworks.md](./automated-evaluation-frameworks.md) — building comprehensive eval frameworks that run automatically.
