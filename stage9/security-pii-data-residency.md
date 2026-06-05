---
title: "9F — Security (PII, Data Residency, Audit Logging)"
description: Security and compliance for LLM applications — PII detection, data residency, audit logging, and GDPR considerations
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, security, pii, gdpr, data-residency, audit-logging, compliance]
---

# 9F — Security (PII, Data Residency, Audit Logging)

**Module:** stage9/security-pii-data-residency.md  
**Goal:** Implement security controls for LLM applications — PII handling, data residency, audit logging, and compliance.  
**Prerequisites:** stage9/slos-error-budgets-alerting.md

---

## 1. LLM Security Challenges

LLMs create unique security challenges:

```
┌─────────────────────────────────────────────────────────────┐
│ LLM SECURITY CHALLENGES                                     │
│                                                             │
│  1. PII IN PROMPTS                                          │
│     Users paste sensitive data into prompts                 │
│     → Need to detect and redact before sending to LLM     │
│                                                             │
│  2. PII IN RESPONSES                                       │
│     LLM may output PII from training data                   │
│     → Need to detect and filter before returning          │
│                                                             │
│  3. DATA RESIDENCY                                         │
│     LLM API calls may process data in different regions    │
│     → Need to know where data is processed                │
│                                                             │
│  4. AUDIT TRAIL                                           │
│     Need to log who asked what, when, and what the model   │
│     returned for compliance                                 │
│                                                             │
│  5. PROMPT INJECTION                                       │
│     Attacker embeds malicious instructions in input         │
│     → Need input validation and sanitization               │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. PII Detection and Redaction

```python
import re
from typing import Optional

class PIIDetector:
    """
    Detect and redact PII from text.
    """
    def __init__(self):
        self.patterns = {
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            "ssn": r'\b\d{3}[-]\d{2}[-]\d{4}\b',
            "credit_card": r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            "ip_address": r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
            "aws_access_key": r'AKIA[0-9A-Z]{16}',
            "gcp_service_account": r'.+@.+\.iam\.gserviceaccount\.com',
            "password": r'password\s*[:=]\s*\S+',
        }

    def detect(self, text: str) -> list[dict]:
        """
        Find all PII entities in text.
        """
        findings = []
        for pii_type, pattern in self.patterns.items():
            for match in re.finditer(pattern, text):
                findings.append({
                    "type": pii_type,
                    "value": match.group(),
                    "start": match.start(),
                    "end": match.end(),
                })
        return findings

    def redact(self, text: str, replacement: str = "[REDACTED]") -> tuple[str, list]:
        """
        Redact all PII from text.
        Returns (redacted_text, redactions_applied).
        """
        redacted = text
        redactions = []

        for pii_type, pattern in self.patterns.items():
            matches = list(re.finditer(pattern, text))
            # Redact in reverse order to preserve positions
            for match in reversed(matches):
                redacted = redacted[:match.start()] + replacement + redacted[match.end():]
                redactions.append({
                    "type": pii_type,
                    "replacement": replacement,
                    "position": match.start(),
                })

        return redacted, redactions


class PIIAwareLLMClient:
    """
    LLM client that automatically redacts PII from prompts and responses.
    """
    def __init__(self, llm_client, pii_detector: PIIDetector):
        self.llm = llm_client
        self.pii = pii_detector

    def chat(self, prompt: str, user_id: str, **kwargs) -> dict:
        # 1. Detect PII in prompt
        prompt_findings = self.pii.detect(prompt)
        prompt_redacted, _ = self.pii.redact(prompt)

        # 2. Log redacted prompt for audit
        self.log_audit(
            event="llm_request",
            user_id=user_id,
            prompt_redacted=prompt_redacted,
            pii_detected=prompt_findings,
        )

        # 3. Call LLM with redacted prompt
        response = self.llm.chat(prompt_redacted, **kwargs)

        # 4. Check response for PII (from training data leakage)
        response_findings = self.pii.detect(response["content"])
        if response_findings:
            # Alert on potential training data PII
            self.alert_security(
                "potential_pii_in_response",
                user_id=user_id,
                pii_types=[f["type"] for f in response_findings]
            )
            response["content"], _ = self.pii.redact(response["content"])

        # 5. Log response
        self.log_audit(
            event="llm_response",
            user_id=user_id,
            response_redacted=response["content"],
            pii_detected=response_findings,
        )

        return response
```

---

## 3. Data Residency

```python
class DataResidencyManager:
    """
    Ensure LLM requests are processed in allowed regions.
    """
    def __init__(self, allowed_regions: list[str]):
        self.allowed_regions = allowed_regions
        self.endpoint_registry = {
            "us-east-1": "https://api.openai.com/v1",
            "eu-west-1": "https://api.openai.com/v1",  # OpenAI EU endpoint
            "us-west-2": "https://api.anthropic.com",
        }

    def get_compliant_endpoint(self, preferred_region: str = None) -> str:
        """
        Get an API endpoint in an allowed region.
        """
        if preferred_region and preferred_region in self.allowed_regions:
            return self.endpoint_registry.get(preferred_region)

        # Find first allowed region
        for region in self.allowed_regions:
            if region in self.endpoint_registry:
                return self.endpoint_registry[region]

        raise DataResidencyError(f"No compliant endpoint found for regions: {self.allowed_regions}")

    def is_compliant(self, region: str) -> bool:
        """Check if a region is compliant for processing."""
        return region in self.allowed_regions


# Usage
class CompliantLLMClient:
    def __init__(self, allowed_regions: list[str]):
        self.residency = DataResidencyManager(allowed_regions)
        self.llm = OpenAIClient()

    def chat(self, prompt: str, user_region: str = None, **kwargs):
        # Verify data residency
        if user_region and not self.residency.is_compliant(user_region):
            raise DataResidencyError(
                f"Cannot process requests from region {user_region}. "
                f"Allowed regions: {self.residency.allowed_regions}"
            )

        # Route to compliant endpoint
        endpoint = self.residency.get_compliant_endpoint()
        # ... call LLM ...
```

---

## 4. Audit Logging

```python
import structlog
from datetime import datetime

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ]
)

logger = structlog.get_logger()

class AuditLogger:
    """
    Comprehensive audit logging for LLM requests.
    """
    def log_request(self, request_id: str, user_id: str, prompt: str,
                    model: str, tenant_id: str = None, metadata: dict = None):
        """
        Log an LLM request for audit and compliance.
        """
        logger.info(
            event="llm_request",
            request_id=request_id,
            user_id=user_id,
            tenant_id=tenant_id,
            model=model,
            prompt_length=len(prompt),
            # Store prompt hash, not content (for privacy)
            prompt_hash=self.hash_prompt(prompt),
            timestamp=datetime.now().isoformat(),
            metadata=metadata or {},
        )

    def log_response(self, request_id: str, response: str,
                      tokens_used: int, latency_ms: float,
                      pii_detected: list = None):
        """
        Log an LLM response for audit.
        """
        logger.info(
            event="llm_response",
            request_id=request_id,
            response_length=len(response),
            response_hash=self.hash_response(response),
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            pii_detected=pii_detected or [],
            timestamp=datetime.now().isoformat(),
        )

    def log_security_event(self, event_type: str, details: dict):
        """
        Log security-relevant events.
        """
        logger.warning(
            event=f"security_{event_type}",
            timestamp=datetime.now().isoformat(),
            **details
        )

    def hash_prompt(self, prompt: str) -> str:
        """Hash prompt for audit without storing content."""
        return hashlib.sha256(prompt.encode()).hexdigest()[:16]

    def query_audit_log(self, user_id: str = None, start_time: datetime = None,
                         end_time: datetime = None, event_type: str = None) -> list:
        """
        Query audit logs for compliance review.
        """
        query = {
            "event_type": event_type,
            "user_id": user_id,
            "timestamp": {
                "$gte": start_time.isoformat() if start_time else None,
                "$lte": end_time.isoformat() if end_time else None,
            }
        }
        return list(audit_db.query({k: v for k, v in query.items() if v}))
```

---

## 5. GDPR Considerations

```
┌─────────────────────────────────────────────────────────────┐
│ GDPR CONSIDERATIONS FOR LLM APPLICATIONS                     │
│                                                             │
│  1. RIGHT TO ACCESS                                        │
│     Users can ask what data the model has about them.       │
│     → Don't store user prompts with PII                     │
│     → Store hashes for audit only                           │
│                                                             │
│  2. RIGHT TO DELETION                                       │
│     Users can request deletion of their data.                │
│     → If you fine-tuned on user data, you must be able     │
│       to retrain without that data                          │
│     → Document training data sources                        │
│                                                             │
│  3. DATA MINIMIZATION                                       │
│     Only collect what you need.                             │
│     → Don't store full prompts unless necessary             │
│     → Use semantic caching to reduce API calls              │
│                                                             │
│  4. PROCESSING BASIS                                       │
│     You need a legal basis for processing user data.        │
│     → Consent or legitimate interest                        │
│     → Document your legal basis                            │
│                                                             │
│  5. DATA PROTECTION BY DESIGN                               │
│     Build privacy in from the start.                        │
│     → PII redaction before LLM calls                       │
│     → Minimize data retention                              │
│     → Anonymize where possible                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: PII Redaction Pipeline

Build a PII redaction pipeline that: (1) detects PII in prompts, (2) redacts before sending to LLM, (3) detects PII in responses, (4) logs all PII detection events.

### Exercise 2: Data Residency Compliance

Design a data residency solution that ensures EU user data is processed only in EU data centers.

### Exercise 3: Audit Log Query

Write a query to find all requests from a specific user in the last 30 days, including prompt hash, response hash, and timestamp.

---

## Next Step

Continue to [aiops-maturity-model.md](./aiops-maturity-model.md) — measuring your AI operations maturity and planning improvements.
