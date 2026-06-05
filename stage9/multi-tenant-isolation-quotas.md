---
title: "9B — Multi-tenant Isolation and Quotas"
description: Isolating tenants in multi-user LLM systems — namespace isolation, quota enforcement, and access control
author: darshan
created: 2026-06-05
tags: [stage-9, aiops, multi-tenant, isolation, quotas, access-control, namespace, rbac]
---

# 9B — Multi-tenant Isolation and Quotas

**Module:** stage9/multi-tenant-isolation-quotas.md  
**Goal:** Design multi-tenant LLM systems that enforce isolation and quotas per tenant.  
**Prerequisites:** stage9/cost-management-routing-caching.md

---

## 1. Multi-tenancy Models

```
┌─────────────────────────────────────────────────────────────┐
│ MULTI-TENANCY MODELS                                        │
│                                                             │
│  SHARED NOTHING:                                           │
│  → Separate database per tenant                            │
│  → Separate Kubernetes namespace per tenant                │
│  → Maximum isolation, maximum cost                        │
│                                                             │
│  SHARED INFRA, ISOLATED DATA:                              │
│  → Shared compute/inference                                │
│  → Isolated data stores (RAG, memory)                     │
│  → Good balance of isolation and efficiency               │
│                                                             │
│  FULLY SHARED:                                             │
│  → Everything shared, tenant ID filter on queries          │
│  → Highest efficiency, lowest isolation                   │
└─────────────────────────────────────────────────────────────┘
```

For most LLM applications: "shared infra, isolated data" is the right balance.

---

## 2. Namespace Isolation

```yaml
# Kubernetes: separate namespace per tenant
apiVersion: v1
kind: Namespace
metadata:
  name: tenant-team-a
  labels:
    tenant: team-a
---
apiVersion: v1
kind: Namespace
metadata:
  name: tenant-team-b
  labels:
    tenant: team-b
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: tenant-a-isolation
  namespace: tenant-team-a
spec:
  podSelector: {}
  policyTypes:
  - Ingress
  - Egress
  # Allow only traffic within tenant namespace
  ingress:
  - from:
    - namespaceSelector:
        matchLabels:
          tenant: team-a
  egress:
  - to:
    - namespaceSelector:
        matchLabels:
          tenant: team-a
    - namespaceSelector:
        matchLabels:
          name: shared-services
```

---

## 3. Quota Enforcement

```python
class TenantQuotaEnforcer:
    """
    Enforce quotas per tenant for LLM usage.
    """
    def __init__(self, redis_client):
        self.redis = redis_client

    def check_quota(self, tenant_id: str, requested_tokens: int) -> tuple[bool, dict]:
        """
        Check if tenant has quota for this request.
        """
        limits = self.get_tenant_limits(tenant_id)

        # Check rate limit (requests per minute)
        rate_key = f"quota:rate:{tenant_id}"
        rate_used = int(self.redis.get(rate_key) or 0)
        if rate_used >= limits["rate_limit_per_minute"]:
            return False, {"reason": "rate_limit_exceeded", "limit": limits["rate_limit_per_minute"]}

        # Check daily token limit
        daily_key = f"quota:daily:{tenant_id}:{date.today()}"
        daily_used = int(self.redis.get(daily_key) or 0)
        if daily_used + requested_tokens > limits["daily_token_limit"]:
            return False, {"reason": "daily_token_limit_exceeded", "limit": limits["daily_token_limit"]}

        # Check concurrent request limit
        concurrent_key = f"quota:concurrent:{tenant_id}"
        concurrent = int(self.redis.get(concurrent_key) or 0)
        if concurrent >= limits["max_concurrent_requests"]:
            return False, {"reason": "concurrent_requests_exceeded", "limit": limits["max_concurrent_requests"]}

        return True, {"limits": limits}

    def record_request(self, tenant_id: str, tokens_used: int):
        """Record usage after successful request."""
        # Increment rate counter (1 minute TTL)
        rate_key = f"quota:rate:{tenant_id}"
        self.redis.incr(rate_key)
        self.redis.expire(rate_key, 60)

        # Increment daily counter
        daily_key = f"quota:daily:{tenant_id}:{date.today()}"
        self.redis.incrby(daily_key, tokens_used)
        self.redis.expire(daily_key, 86400 * 2)

        # Increment concurrent counter
        concurrent_key = f"quota:concurrent:{tenant_id}"
        self.redis.incr(concurrent_key)

    def release_concurrent_slot(self, tenant_id: str):
        """Release a concurrent request slot when request completes."""
        concurrent_key = f"quota:concurrent:{tenant_id}"
        self.redis.decr(concurrent_key)
```

---

## 4. Tenant-Aware RAG

```python
class TenantAwareRAG:
    """
    RAG pipeline that enforces tenant data isolation.
    """
    def __init__(self, vector_db, tenant_config: dict):
        self.vector_db = vector_db
        self.tenants = tenant_config

    def retrieve(self, query: str, tenant_id: str) -> list[dict]:
        """
        Retrieve documents only for the specified tenant.
        """
        # Verify tenant exists
        if tenant_id not in self.tenants:
            raise TenantNotFoundError(f"Tenant {tenant_id} not found")

        # Add tenant filter to query
        tenant_filter = {"tenant_id": tenant_id}

        results = self.vector_db.query(
            embed(query),
            filter=tenant_filter,
            top_k=self.tenants[tenant_id]["retrieval_top_k"]
        )

        # Verify all results belong to tenant
        for doc in results:
            if doc.metadata.get("tenant_id") != tenant_id:
                raise SecurityError(f"Cross-tenant data leak detected: {doc.id}")

        return results

    def index_document(self, doc: dict, tenant_id: str):
        """
        Index a document for a specific tenant.
        """
        # Tag document with tenant ID
        doc.metadata["tenant_id"] = tenant_id

        # Enforce tenant-specific indexing limits
        tenant_config = self.tenants[tenant_id]
        current_doc_count = self.get_tenant_doc_count(tenant_id)

        if current_doc_count >= tenant_config["max_documents"]:
            raise QuotaExceededError(f"Tenant {tenant_id} exceeded document limit")

        self.vector_db.upsert(doc)
```

---

## 5. Access Control

```python
from functools import wraps

class TenantAccessControl:
    """
    Role-based access control for multi-tenant LLM systems.
    """
    def __init__(self):
        self.permissions = {
            "admin": ["read", "write", "delete", "manage_quota", "view_costs"],
            "developer": ["read", "write", "view_own_costs"],
            "viewer": ["read", "view_own_costs"],
            "api_key": ["read"],  # API keys have minimal permissions
        }

    def check_permission(self, tenant_id: str, user_role: str, action: str) -> bool:
        """Check if user role has permission for action."""
        role_perms = self.permissions.get(user_role, [])
        return action in role_perms

    def require_permission(self, action: str):
        """Decorator to enforce permission checks."""
        def decorator(func):
            @wraps(func)
            def wrapper(self, tenant_id: str, user_role: str, *args, **kwargs):
                if not self.check_permission(tenant_id, user_role, action):
                    raise PermissionDeniedError(
                        f"Role {user_role} cannot perform {action} in tenant {tenant_id}"
                    )
                return func(self, tenant_id, *args, **kwargs)
            return wrapper
        return decorator

    @require_permission("write")
    def update_prompt(self, tenant_id: str, user_role: str, prompt_id: str, content: str):
        """Update a prompt (requires write permission)."""
        # ... update logic ...
        pass
```

---

## 6. Tenant Onboarding

```python
class TenantOnboarding:
    """
    Onboard a new tenant to the multi-tenant LLM system.
    """
    def __init__(self, k8s_client, vault_client, tenant_config: dict):
        self.k8s = k8s_client
        self.vault = vault_client
        self.config = tenant_config

    def onboard(self, tenant_id: str, tier: str = "standard") -> dict:
        """
        Onboard a new tenant with appropriate resources.
        """
        # 1. Create Kubernetes namespace
        self.k8s.create_namespace(f"tenant-{tenant_id}")

        # 2. Create tenant-specific credentials
        api_key = self.generate_api_key()
        self.vault.store(f"tenants/{tenant_id}/api_key", api_key)

        # 3. Set up tenant quotas
        quotas = self.config["tiers"][tier]
        self.setup_quotas(tenant_id, quotas)

        # 4. Initialize tenant data stores
        self.initialize_data_stores(tenant_id)

        # 5. Create default RAG index
        self.create_default_index(tenant_id)

        # 6. Send welcome notification
        self.send_welcome_email(tenant_id, api_key)

        return {
            "tenant_id": tenant_id,
            "api_key": api_key,
            "quotas": quotas,
            "status": "active",
        }
```

---

## Exercises

### Exercise 1: Quota Enforcement

Build a quota enforcement system that limits tenants by: (1) requests per minute, (2) tokens per day, (3) concurrent requests.

### Exercise 2: Tenant Isolation

Design a tenant isolation solution that ensures: (1) tenant A's RAG data is never returned to tenant B, (2) rate limiting is per-tenant.

### Exercise 3: Tiered Access

Design a tiered access system with free/standard/enterprise tiers. What quotas and features differ between tiers?

---

## Next Step

Continue to [observability-stack-llm.md](./observability-stack-llm.md) — building an observability stack specifically for LLM systems.
