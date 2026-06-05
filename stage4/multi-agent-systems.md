---
title: "4C — Multi-Agent Systems"
description: Agent collaboration, role assignment, supervisor patterns, and orchestration
author: darshan
created: 2026-06-05
tags: [stage-4, agents, multi-agent, collaboration, supervisor, orchestration, agent-teams]
---

# 4C — Multi-Agent Systems

**Module:** stage4/multi-agent-systems.md  
**Goal:** Understand how to coordinate multiple agents working together — from supervisor patterns to fully autonomous teams.  
**Prerequisites:** stage4/planning-and-reasoning.md

---

## 1. When One Agent Isn't Enough

Single agents work for single-domain tasks. Multi-agent systems emerge when:

```
┌─────────────────────────────────────────────────────────────┐
│ MULTI-AGENT TRIGGERS                                       │
│                                                             │
│  1. Task requires multiple domains (K8s + AWS + Networking) │
│  2. Different expertise needed (SRE + Developer + Security)│
│  3. Scale requires parallel processing                     │
│  4. Different trust levels needed (read vs write actions)  │
└─────────────────────────────────────────────────────────────┘
```

Example: A production incident involves the network layer, the application layer, and the infrastructure layer. One agent can't be expert in all three. Three specialized agents, coordinated, can handle it.

---

## 2. The Supervisor Pattern

A **supervisor** agent coordinates specialized sub-agents:

```python
def supervisor_agent(query: str, sub_agents: dict, llm_client) -> str:
    """
    Supervisor decides which sub-agent handles each part of the task.
    """
    messages = [
        {"role": "system", "content": f"""You are a supervisor agent.
You have these specialized sub-agents available:

{format_agents(sub_agents)}

Your job:
1. Analyze the user's request
2. Decide which sub-agent(s) to involve
3. Formulate the task for each sub-agent
4. Synthesize the results into a final answer

Available agents: {list(sub_agents.keys())}"""},
        {"role": "user", "content": query}
    ]

    # Supervisor reasons about who does what
    plan = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=messages
    )

    # Parse the plan and dispatch to appropriate agents
    agent_calls = parse_supervisor_plan(plan.choices[0].message.content)

    results = {}
    for agent_name, task in agent_calls:
        sub_agent = sub_agents[agent_name]
        results[agent_name] = sub_agent.run(task)

    # Supervisor synthesizes
    final_response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Synthesize these results into a coherent answer:

Results: {json.dumps(results)}
Original query: {query}"""
        }]
    )

    return final_response.choices[0].message.content
```

---

## 3. Sequential Pipeline: Agents as Stages

Simple multi-agent pattern: each agent handles one stage of a pipeline:

```python
def pipeline_agents(query: str, stages: list) -> str:
    """
    stages = [research_agent, analysis_agent, writer_agent]
    Each agent receives the output of the previous agent.
    """
    current_output = query

    for stage in stages:
        current_output = stage.run(current_output)

    return current_output

# Example: incident response pipeline
incident_pipeline = [
    # Stage 1: Triage — classify the incident
    TriageAgent(system_prompt="You classify incident severity..."),

    # Stage 2: Investigate — dig into the root cause
    InvestigationAgent(system_prompt="You investigate root cause..."),

    # Stage 3: Remediate — suggest fixes
    RemediationAgent(system_prompt="You suggest fixes..."),

    # Stage 4: Document — write the postmortem
    DocumentationAgent(system_prompt="You write postmortems..."),
]

result = pipeline_agents("API latency spike in production", incident_pipeline)
```

Each agent is specialized, simple, and testable. The pipeline orchestrates them.

---

## 4. Parallel Agents with Aggregation

For tasks that can be broken into independent parts:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def parallel_investigation(query: str, agents: list) -> str:
    """
    Run multiple agents in parallel, aggregate results.
    """
    # Decompose query into sub-tasks for each agent
    sub_tasks = decompose_for_agents(query, agents)

    # Execute all agents in parallel
    with ThreadPoolExecutor(max_workers=len(agents)) as executor:
        futures = {
            executor.submit(agent.run, task): agent
            for agent, task in zip(agents, sub_tasks)
        }

        results = {}
        for future in as_completed(futures):
            agent = futures[future]
            try:
                results[agent.name] = future.result()
            except Exception as e:
                results[agent.name] = f"Error: {e}"

    # Aggregate results
    return aggregate(results, query)
```

Example: Investigating a cluster issue by querying multiple namespaces in parallel:

```python
agents = [
    KubernetesAgent(namespace="production"),
    KubernetesAgent(namespace="staging"),
    KubernetesAgent(namespace="default"),
]

results = parallel_investigation("Find all pods with restart count > 10", agents)
# Aggregates results from all 3 namespaces
```

---

## 5. Agent Collaboration Protocols

When agents need to share information, define a protocol:

### Handoff Protocol

```python
def handoff(agent_a, agent_b, context: dict):
    """
    Agent A hands off to Agent B with accumulated context.
    """
    return {
        "from": agent_a.name,
        "to": agent_b.name,
        "context": context,
        "instruction": f"Continue from where {agent_a.name} left off."
    }

# In agent_a's execution:
if should_handoff():
    handoff_result = handoff(
        agent_a=self,
        agent_b=agent_b,
        context={"findings": findings, "state": current_state}
    )
    return agent_b.run(handoff_result)
```

### Shared Memory Protocol

```python
class SharedMemory:
    """Agents communicate through shared blackboard."""

    def __init__(self):
        self.state = {}  # key-value store
        self.log = []    # append-only log

    def write(self, agent: str, key: str, value: any):
        self.state[key] = value
        self.log.append({"agent": agent, "action": "write", "key": key})

    def read(self, agent: str, key: str) -> any:
        self.log.append({"agent": agent, "action": "read", "key": key})
        return self.state.get(key)

    def read_all(self, agent: str) -> dict:
        self.log.append({"agent": agent, "action": "read_all"})
        return self.state.copy()
```

---

## 6. Multi-Agent Anti-Patterns

| Anti-Pattern | Problem | Solution |
|-------------|---------|---------|
| **Too many agents** | Coordination overhead exceeds value | Keep ≤5 agents unless scale demands more |
| **Agents with overlapping responsibilities** | Conflicts, duplicated work | Clear role boundaries |
| **No error handling between agents** | One agent failure cascades | Add try/catch and graceful degradation |
| **Sequential when parallel possible** | Slow execution | Identify independent agents, run in parallel |
| **No shared context protocol** | Agents work on stale information | Explicit handoffs or shared memory |

---

## 7. Real-World Multi-Agent: Incident Response

```python
# Incident response team of agents
incident_team = {
    "supervisor": SupervisorAgent(
        role="Incident Commander",
        system_prompt="You coordinate the incident response team..."
    ),
    "triage": TriageAgent(
        role="Triage Specialist",
        tools=[kubectl_get, kubectl_describe, kubectl_top]
    ),
    "network": NetworkAgent(
        role="Network Specialist",
        tools=[kubectl_get_netpol, kubectl_get_svc, check_ingress]
    ),
    "app": AppAgent(
        role="Application Specialist",
        tools=[kubectl_logs, kubectl_events, check_deployment]
    ),
    "infra": InfraAgent(
        role="Infrastructure Specialist",
        tools=[kubectl_get_nodes, check_aws_resources]
    ),
    "writer": WriterAgent(
        role="Documentation",
        tools=[write_file]
    )
}

def run_incident_response(incident_description: str) -> dict:
    # Supervisor decomposes and assigns
    plan = supervisor.decompose(incident_description)

    # Parallel execution of independent investigations
    if plan["network_investigation"] and plan["app_investigation"]:
        # These can run in parallel
        network_results, app_results = parallel(
            incident_team["network"].investigate(plan["network"]),
            incident_team["app"].investigate(plan["app"])
        )

    # Sequential handoffs
    triage_results = incident_team["triage"].assess(incident_description)
    infra_results = incident_team["infra"].investigate(triage_results)

    # Supervisor synthesizes
    final_report = supervisor.synthesize({
        "triage": triage_results,
        "network": network_results,
        "app": app_results,
        "infra": infra_results
    })

    incident_team["writer"].document(final_report)
    return final_report
```

---

## Exercises

### Exercise 1: Pattern Selection

For each scenario, which multi-agent pattern fits?

1. Three different agents investigate three different namespaces in parallel.
2. One agent coordinates a Kubernetes investigation, then hands off to a documentation agent.
3. An agent first classifies an incident, then runs different sub-agents based on severity.

### Exercise 2: Anti-Pattern

A team builds a 12-agent system where every agent can call every other agent "as needed." What goes wrong?

### Exercise 3: Design a Team

Design a 4-agent team for a "Kubernetes consulting assistant" that helps users design, deploy, and operate clusters. What are the agent roles and boundaries?

---

## Next Step

Continue to [memory-in-agents.md](./memory-in-agents.md) — short-term, long-term, and episodic memory patterns.
