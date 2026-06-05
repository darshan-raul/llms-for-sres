---
title: "4H — Context Engineering"
description: Prompt context optimization, context construction, and maximizing the value of the context window
author: darshan
created: 2026-06-05
tags: [stage-4, agents, context-engineering, context-window, prompt-context, context-optimization]
---

# 4H — Context Engineering

**Module:** stage4/context-engineering.md  
**Goal:** Master the craft of constructing the perfect context for agent prompts — what to include, what to exclude, and how to organize it.  
**Prerequisites:** stage4/memory-in-agents.md

---

## 1. Context Is the Art of What to Include

The context window is the agent's working memory. What you put in it determines what the agent can reason about. Poor context = poor reasoning. This is different from token budgeting (Stage 2F) — that's about staying within limits. This is about optimizing what you put in those tokens.

```
┌─────────────────────────────────────────────────────────────┐
│ CONTEXT ENGINEERING vs TOKEN BUDGETING                     │
│                                                             │
│  Token Budgeting: "How many tokens can I fit?"             │
│  Context Engineering: "What should I put in those tokens?" │
│                                                             │
│  Token budgeting = capacity management                     │
│  Context engineering = content selection + organization     │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. The Context Composition Stack

A well-engineered context has layers:

```python
@dataclass
class AgentContext:
    """
    Layers of context, from most to least important.
    """
    # Layer 1: Current task and goal
    task: str = ""

    # Layer 2: Relevant memories (retrieved from long-term memory)
    memories: list[str] = field(default_factory=list)

    # Layer 3: Session history (relevant excerpts, not full history)
    session_history: list[str] = field(default_factory=list)

    # Layer 4: Tool definitions (only the tools relevant to this task)
    available_tools: list[dict] = field(default_factory=list)

    # Layer 5: Constraints and policies
    constraints: str = ""

    # Layer 6: Examples (few-shot, if task is novel)
    examples: list[dict] = field(default_factory=list)

    def build(self) -> str:
        """Compose all layers into a single context string."""
        parts = []

        if self.task:
            parts.append(f"## TASK\n{self.task}")

        if self.memories:
            parts.append(f"## RELEVANT CONTEXT\n" + "\n".join(f"- {m}" for m in self.memories))

        if self.session_history:
            parts.append(f"## SESSION HISTORY\n" + "\n".join(f"- {h}" for h in self.session_history))

        if self.available_tools:
            parts.append(f"## AVAILABLE TOOLS\n" + format_tools(self.available_tools))

        if self.constraints:
            parts.append(f"## CONSTRAINTS\n{self.constraints}")

        if self.examples:
            parts.append(f"## EXAMPLES\n" + format_examples(self.examples))

        return "\n\n".join(parts)
```

---

## 3. Context Relevance Filtering

Don't dump everything. Filter context to what's relevant:

```python
def filter_relevant_context(context_items: list[dict], query: str, embed_model, max_items: int = 20) -> list[dict]:
    """
    Score each context item by relevance to the query and return top-k.
    """
    query_emb = embed_model.encode(query)

    scored = []
    for item in context_items:
        item_emb = embed_model.encode(item["text"])
        score = cosine_similarity(query_emb, item_emb)
        scored.append((score, item))

    # Sort by score descending, take top-k
    ranked = sorted(scored, key=lambda x: x[0], reverse=True)
    return [item for _, item in ranked[:max_items]]
```

**Context items to filter:**
- Session history → keep only items related to current task
- Memory retrievals → keep only items semantically similar to query
- Tool definitions → keep only tools that might be relevant to this task type
- Examples → keep only examples of similar tasks

---

## 4. Structured Context Headers

Organize context with clear headers. The agent uses these to navigate:

```python
SYSTEM_PROMPT_TEMPLATE = """You are a {role} agent.

## YOUR CAPABILITIES
You have access to these tools:
{tool_definitions}

## YOUR CONSTRAINTS
- Always explain what you are doing before taking action
- If a tool fails, diagnose the error and try an alternative approach
- Never perform destructive actions without explicit human approval
- If you are unsure, ask for clarification

## CURRENT TASK
{task}

## RELEVANT CONTEXT
{retrieved_memories}

## SESSION HISTORY
{session_summary}

## TOOL RESULTS SO FAR
{tool_results}

## EXAMPLES (if applicable)
{examples}
"""
```

**Why headers matter:** The model uses structural cues to route attention. Clear headers let the model find relevant context quickly, especially in long context windows.

---

## 5. Context Window Saturation

When context is nearly full, decide what to keep vs drop:

```python
def compress_context(context: AgentContext, max_tokens: int, llm_client) -> AgentContext:
    """
    When context exceeds max_tokens, compress strategically.
    """
    current_tokens = estimate_tokens(context.build())

    if current_tokens <= max_tokens:
        return context

    # Priority order (most important = last to drop):
    #1. Current task (never drop)
    # 2. Tool results so far (keep recent, drop old)
    # 3. Session history (summarize if needed)
    # 4. Memories (drop least relevant)
    # 5. Examples (drop if still room)

    compressed = AgentContext()
    compressed.task = context.task  # never drop

    # Compress tool results: keep last 5
    compressed.tool_results = context.tool_results[-5:]

    # Compress session history: summarize if needed
    if context.session_history:
        history_tokens = estimate_tokens("\n".join(context.session_history))
        if history_tokens > max_tokens * 0.3:
            compressed.session_history = [summarize_history(context.session_history)]
        else:
            compressed.session_history = context.session_history

    # Compress memories: drop lowest relevance
    compressed.memories = context.memories[:10]  # keep top 10

    # Drop examples if still over limit
    if estimate_tokens(compressed.build()) > max_tokens:
        compressed.examples = []

    return compressed
```

---

## 6. Context for Different Task Types

Different tasks need different context composition:

```python
def build_context_for_task(task_type: str, **kwargs) -> AgentContext:
    """
    Task-specific context composition.
    """
    if task_type == "investigation":
        return AgentContext(
            task=kwargs["task"],
            memories=kwargs["relevant_facts"],
            session_history=kwargs["session_history"],
            available_tools=KUBERNETES_TOOLS,  # investigation tools
            constraints="Be thorough. Check multiple sources before concluding.",
            examples=kwargs.get("past_investigations", [])
        )

    elif task_type == "modification":
        return AgentContext(
            task=kwargs["task"],
            memories=kwargs["relevant_facts"],
            session_history=[],
            available_tools=kwargs["tools"],
            constraints="Require human approval for all destructive actions. Create backup before modification.",
            examples=[]
        )

    elif task_type == "read_only_review":
        return AgentContext(
            task=kwargs["task"],
            memories=kwargs.get("relevant_facts", []),
            session_history=[],
            available_tools=READ_ONLY_TOOLS,
            constraints="This is read-only. Do not make any changes.",
            examples=[]
        )
```

---

## 7. Dynamic Context: Context Updates During Execution

Context evolves as the agent works. Update it dynamically:

```python
def update_context_during_execution(context: AgentContext, tool_result: dict, iteration: int) -> AgentContext:
    """
    After each tool call, update the context with the result.
    """
    # Add the tool result to the working context
    context.tool_results.append({
        "iteration": iteration,
        "tool": tool_result["tool_name"],
        "result_summary": summarize_for_context(tool_result["result"]),
        "raw_result": tool_result["result"]  # keep raw for later if needed
    })

    # If the result reveals new information, update memories
    if tool_result.get("new_facts"):
        context.new_facts = tool_result["new_facts"]

    # Update task understanding if agent gained new insight
    if tool_result.get("task_progress"):
        context.task_progress = tool_result["task_progress"]

    return context
```

---

## 8. Context Engineering Anti-Patterns

| Anti-Pattern | Problem | Fix |
|-------------|---------|-----|
| **Dump everything** | Noise drowns signal | Filter by relevance |
| **No organization** | Agent can't find what matters | Use clear headers and sections |
| **Old context first** | Recent context gets truncated | Put most important context last |
| **No constraints** | Agent makes unintended changes | Always include constraints |
| **Static context** | Context doesn't evolve with task | Update context dynamically |
| **Redundant context** | Wastes tokens on duplicates | Deduplicate before building |

---

## Exercises

### Exercise 1: Context Composition

For this task: "Investigate the high CPU usage on the production cluster"

What goes in each layer of the context?

### Exercise 2: Context Compression

Your context is 120K tokens and the limit is 100K. The breakdown:
- Task: 50 tokens
- Session history: 30K tokens
- Memories: 40K tokens
- Tool definitions: 20K tokens
- Examples: 30K tokens

What do you compress and how?

### Exercise 3: Relevance Filtering

Design a relevance scoring function that scores session history items for a given query. What signals would you use?

---

## Next Step

Continue to [agent-harnesses.md](./agent-harnesses.md) — testing frameworks, agent sandboxes, and harness architectures.
