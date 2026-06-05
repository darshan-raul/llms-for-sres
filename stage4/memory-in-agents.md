---
title: "4D — Memory in Agents"
description: Short-term, long-term, and episodic memory — how agents remember across interactions
author: darshan
created: 2026-06-05
tags: [stage-4, agents, memory, short-term, long-term, episodic-memory, session-memory]
---

# 4D — Memory in Agents

**Module:** stage4/memory-in-agents.md  
**Goal:** Build agents that remember across interactions — from session memory to persistent knowledge.  
**Prerequisites:** stage4/multi-agent-systems.md

---

## 1. Why Memory Matters

An agent without memory is stateless — every conversation starts fresh:

```
Without memory:
  User: "Check the api pods in production"
  Agent: → get_pods(namespace="production")
  User: "Are they healthy?"
  Agent: → get_pods(namespace="production")  # asks again, no context

With memory:
  User: "Check the api pods in production"
  Agent: → get_pods(namespace="production")
  Agent remembers: "api pods were checked, found 3 running"
  User: "Are they healthy?"
  Agent: Already knows the pod state, confirms they're healthy
```

Memory is what makes agents useful for real work — you don't want to re-explain your infrastructure every time.

---

## 2. Types of Agent Memory

```
┌─────────────────────────────────────────────────────────────┐
│                    AGENT MEMORY                             │
│                                                             │
│  SHORT-TERM (Context Window)                               │
│  ├── What's in the current conversation                    │
│  ├── Tool call history                                     │
│  └── Recent reasoning steps                                │
│  → Limited by context window size                          │
│                                                             │
│  LONG-TERM (Persistent Storage)                             │
│  ├── Learned facts about the environment                   │
│  ├── User preferences and patterns                          │
│  └── Accumulated knowledge                                  │
│  → Unlimited, but requires retrieval                       │
│                                                             │
│  EPISODIC (Session History)                                │
│  ├── What happened in past sessions                         │
│  ├── Past successes and failures                           │
│  └── User context and projects                             │
│  → Enables learning from experience                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Short-Term Memory: Conversation Context

The context window is your short-term memory — what's currently in the conversation:

```python
def build_context_window(messages: list, max_tokens: int = 100_000) -> list:
    """
    Keep the most recent messages that fit in the context window.
    """
    total_tokens = 0
    result = []

    for msg in reversed(messages):
        msg_tokens = estimate_tokens(msg["content"])
        if total_tokens + msg_tokens <= max_tokens:
            result.insert(0, msg)
            total_tokens += msg_tokens
        else:
            break

    return result
```

**Key operations:**
- Keep recent messages (last N turns)
- Summarize old messages when approaching the limit
- Prioritize tool call results over conversation

---

## 4. Summarization: Compressing Long Context

When context gets full, summarize to preserve key information:

```python
def summarize_old_messages(messages: list, current_query: str) -> str:
    """
    Summarize the conversation history while preserving what's relevant
    to the current query.
    """
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Summarize this conversation history.
Preserve:
- Key facts established
- User preferences mentioned
- Important decisions made
- Open questions or unresolved issues

Discard:
- Routine exchanges
- Exploratory conversation that didn't lead anywhere

Current query context: {current_query}

Conversation:
{format_messages(messages)}

Summary:"""
        }]
    )
    return response.choices[0].message.content
```

**The summary becomes a compact replacement for the full history:**

```
Summary of session:
- User is managing a production Kubernetes cluster
- Found 3 OOMKilled pods in the api namespace (pods: api-7f4b, api-9z2x, api-3mn1)
- Suggested checking memory limits, user has not yet done this
- User wants to understand root cause before restarting pods
- Open: memory limit check, restart decision pending root cause
```

---

## 5. Long-Term Memory: Persistent Knowledge

Agents can accumulate persistent knowledge about the environment:

```python
class LongTermMemory:
    """Persistent storage of learned facts."""

    def __init__(self, vector_db, key_value_db):
        self.vector_db = vector_db      # for semantic retrieval
        self.kv_db = key_value_db      # for explicit key-value facts

    def store_fact(self, fact: str, metadata: dict = None):
        """Store a fact for later retrieval."""
        # Embed and store in vector DB
        emb = embed(fact)
        self.vector_db.upsert({"id": uuid(), "text": fact, "embedding": emb, "metadata": metadata})

        # Also store in key-value for explicit lookup
        if metadata and "key" in metadata:
            self.kv_db.set(metadata["key"], {"fact": fact, "metadata": metadata})

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """Retrieve facts relevant to a query."""
        results = self.vector_db.query(embed(query), top_k=top_k)
        return [r["text"] for r in results]

    def get(self, key: str) -> dict | None:
        """Get an explicit fact by key."""
        return self.kv_db.get(key)

# Usage:
memory.store_fact(
    "The production cluster has 12 nodes, 3 in us-east-1a, 5 in us-east-1b, 4 in us-east-1c",
    metadata={"key": "prod_node_count", "type": "cluster_config"}
)
memory.store_fact(
    "The api-server deployment uses 2Gi memory limit per pod",
    metadata={"key": "api_memory_limit", "type": "resource_config"}
)

# Later, agent can retrieve:
facts = memory.retrieve("memory limits for api pods")
# → ["The api-server deployment uses 2Gi memory limit per pod"]
```

---

## 6. Episodic Memory: Learning from Sessions

Episodic memory stores past sessions so the agent can learn from experience:

```python
class EpisodicMemory:
    """Store and retrieve past interaction episodes."""

    def store_episode(episode: dict):
        """
        episode = {
            "session_id": "abc123",
            "timestamp": "2026-06-05T10:00:00Z",
            "query": "Debug OOMKilled pods in api namespace",
            "actions": ["kubectl_top_pod", "kubectl_describe"],
            "result": "Found memory limit too low",
            "outcome": "success",
            "user_rating": 5
        }
        """
        emb = embed(f"{episode['query']} {episode['result']}")
        vector_db.upsert({
            "id": episode["session_id"],
            "embedding": emb,
            "text": json.dumps(episode),
            "metadata": {"timestamp": episode["timestamp"], "outcome": episode["outcome"]}
        })

    def retrieve_similar(query: str, outcome: str = "success") -> list:
        """Find past episodes similar to current query."""
        results = vector_db.query(embed(query), top_k=10)
        return [r for r in results if r["metadata"]["outcome"] == outcome]
```

**The agent learns:**
- "Last time user asked about OOMKilled, I found the memory limit was too low"
- "The kubectl_top_pod approach worked well"
- "User gave high rating when I explained the root cause before suggesting fixes"

---

## 7. Memory Retrieval at Query Time

Memory is useless if you can't retrieve it at the right moment:

```python
def retrieve_memory(query: str, memory: LongTermMemory, session_memory: EpisodicMemory) -> str:
    """
    Retrieve relevant memories to include in the context.
    """
    memories = []

    # Short-term: recent conversation already in context window
    # Long-term: retrieve relevant facts
    long_term = memory.retrieve(query, top_k=3)
    if long_term:
        memories.append(f"Relevant facts: {', '.join(long_term)}")

    # Episodic: find similar past sessions
    similar = session_memory.retrieve_similar(query)
    if similar:
        episodes = [json.loads(e["text"]) for e in similar[:3]]
        memories.append(f"Past experiences: {[e['query'] + ' → ' + e['result'] for e in episodes]}")

    if memories:
        return "\n\n".join(memories)
    return ""
```

---

## 8. The Memory-Retrieval Decision

Not every query needs memory. Use memory when:

```
┌─────────────────────────────────────────────────────────────┐
│ USE MEMORY WHEN:                                           │
│                                                             │
│  ✓ User references something from earlier in the session    │
│  ✓ User asks about "my cluster" or "the production setup"  │
│  ✓ User asks "have we seen this before?"                   │
│  ✓ Agent has learned something worth remembering           │
│                                                             │
│ DON'T USE MEMORY WHEN:                                     │
│  ✗ User asks something completely new                      │
│  ✗ User explicitly changes context ("actually, let's talk │
│    about a different cluster")                              │
│  ✗ Explicitly reset requested                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Exercises

### Exercise 1: Memory Type

For each scenario, which type of memory is being used?

1. Agent says "Based on what you told me earlier about the production cluster..."
2. Agent looks up "OOMKilled" facts it stored last week.
3. User asks about something that happened in last Tuesday's session.

### Exercise 2: Summarization Threshold

When should an agent summarize old messages? What metrics would you track to decide?

### Exercise 3: Memory Design

Design the memory system for an agent that manages a user's Kubernetes clusters across multiple cloud providers. What facts would you store long-term?

---

## Next Step

Continue to [autonomous-agents.md](./autonomous-agents.md) — fully autonomous agents, autonomy levels, and safety constraints.
