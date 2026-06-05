---
title: "3H — Knowledge Graphs + RAG"
description: Knowledge graphs for multi-hop reasoning, entity extraction, and structured retrieval
author: darshan
created: 2026-06-05
tags: [stage-3, rag, knowledge-graph, graph-rag, multi-hop, entity-extraction, neo4j]
---

# 3H — Knowledge Graphs + RAG

**Module:** stage3/knowledge-graphs-rag.md  
**Goal:** Use knowledge graphs to enable multi-hop reasoning that pure vector retrieval can't handle.  
**Prerequisites:** stage3/production-rag-patterns.md

---

## 1. The Multi-Hop Problem

Vector retrieval handles: "What is a PodDisruptionBudget?"

But what about: "Which services are at risk if the node running the API server pod is evicted?"

This requires **multi-hop reasoning**:
```
Hop 1: Find the node running the API server pod
Hop 2: Find all pods scheduled on that node
Hop 3: Find the services those pods belong to
Hop 4: Assess risk based on service criticality
```

Pure vector RAG can't chain hops — it retrieves what's similar to the query, but it can't traverse relationships. **Knowledge graphs** store relationships explicitly, enabling traversal.

---

## 2. What Is a Knowledge Graph?

A knowledge graph stores data as a **graph of entities and relationships**:

```
┌─────────────────────────────────────────────────────────────┐
│ Knowledge Graph Structure │
│                                                             │
│   Node: "api-server-pod"                                     │
│     type: Pod │
│     namespace: production │
│     labels: {app: api-server}                                │
│                                                             │
│   Node: "node-3"                                             │
│     type: Node │
│     resources: {cpu: 32, memory: 128Gi}                      │
│                                                             │
│   Relationship: "api-server-pod" —scheduled_on→ "node-3" │
│   Relationship: "api-server-pod" —part_of→ "api-service"    │
│   Relationship: "api-service" —exposes→ "port: 443"        │
└─────────────────────────────────────────────────────────────┘
```

**Graphs vs Vectors:**

| Aspect | Vector RAG | Knowledge Graph RAG |
|--------|-----------|-------------------|
| **Data model** | Unstructured text chunks | Entities + relationships |
| **Strength** | Semantic similarity | Relationship traversal |
| **Good for** | "What mentions X?" | "What is connected to X through Y?" |
| **Handles** | Synonyms, paraphrases | Explicit relationships, multi-hop |
| **Updates** | Re-embed affected chunks | Add/update nodes and edges |

---

## 3. Building a Kubernetes Knowledge Graph

### Entity Extraction

Extract entities from documents using an LLM:

```python
def extract_entities(text: str) -> list[dict]:
    """Extract Kubernetes entities from text."""
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Extract Kubernetes entities from this text.
Return a JSON array of entities with type, name, and properties.

Text: {text}

Entities:"""
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

# Example output:
# [
#   {"type": "Pod", "name": "api-server-7f4b", "namespace": "production"},
#   {"type": "Node", "name": "node-3", "resources": {"cpu": 32}},
#   {"type": "Service", "name": "api-svc", "port": 443}
# ]
```

### Relationship Extraction

```python
def extract_relationships(text: str, entities: list) -> list[dict]:
    """Extract relationships between entities."""
    response = llm_client.chat.completions.create(
        messages=[{
            "role": "user",
            "content": f"""Extract relationships between these entities.
Return a JSON array of {{"from": "...", "relationship": "...", "to": "..."}}.

Entities: {json.dumps(entities)}

Text: {text}

Relationships:"""
        }]
    )
    return json.loads(response.choices[0].message.content)

# Example output:
# [
#   {"from": "api-server-7f4b", "relationship": "scheduled_on", "to": "node-3"},
#   {"from": "api-server-7f4b", "relationship": "part_of", "to": "api-svc"}
# ]
```

### Storing in Neo4j

```python
from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "[REDACTED]"))

def insert_entity(entity: dict):
    with driver.session() as session:
        session.run("""
            MERGE (e:Kubernetes {name: $name})
            SET e.type = $type,
 e.namespace = $namespace,
                e.properties = $properties
        """, name=entity["name"], type=entity["type"],
 namespace=entity.get("namespace", ""),
           properties=json.dumps(entity.get("properties", {})))

def insert_relationship(rel: dict):
    with driver.session() as session:
        session.run("""
            MATCH (a:Kubernetes {name: $from}),
 (b:Kubernetes {name: $to})
            MERGE (a)-[r:REL {type: $relationship}]->(b)
        """, from=rel["from"], to=rel["to"], relationship=rel["relationship"])
```

---

## 4. Graph RAG Query Patterns

### Single-Hop Query

"What pods are on node-3?"

```python
def query_single_hop(entity: str, relationship: str) -> list:
    with driver.session() as session:
        result = session.run("""
            MATCH (e:Kubernetes {name: $entity})-[r:REL {type: $rel}]->(target)
            RETURN target.name, target.type
        """, entity=entity, rel=relationship)
        return [dict(record) for record in result]
```

### Multi-Hop Query

"What services are at risk if node-3 fails?"

```python
def query_multi_hop(start_node: str, hops: list) -> list:
    """
    hops = [
        {"relationship": "scheduled_on", "direction": "from"},
        {"relationship": "part_of", "direction": "from"},
        {"relationship": "exposes", "direction": "from"}
    ]
    """
    # Build a Cypher query dynamically
    query = "MATCH (start:Kubernetes {name: $start})"
    match_clause = "(start)"
    return_vars = ["result"]

    for i, hop in enumerate(hops):
        if hop["direction"] == "from":
            match_clause += f"-[:REL {{type: '{hop['relationship']}'}}]->(result{i+1})"
 else:
            match_clause += f"<-[:REL {{type: '{hop['relationship']}'}}]-(result{i+1})"
        return_vars.append(f"result{i+1}")

    query += f"MATCH {match_clause}"
    query += f" RETURN DISTINCT {', '.join(return_vars)}"

    with driver.session() as session:
        result = session.run(query, start=start_node)
        return [dict(record) for record in result]
```

---

## 5. Graph RAG vs Vector RAG: When to Use Which

```
┌─────────────────────────────────────────────────────────────┐
│ Use VECTOR RAG when:                                       │
│   - Query is about information in documents │
│   - Answer requires synthesizing prose from multiple docs  │
│   - Query uses synonyms, paraphrases │
│   - Speed is critical (simple embedding lookup)           │
│                                                             │
│ Use GRAPH RAG when:                                         │
│   - Query is about relationships between entities          │
│   - Answer requires traversing connected facts │
│   - Query is multi-hop ("A → B → C → D")                   │
│   - You need structured, interpretable retrieval │
│                                                             │
│ Use HYBRID (Graph + Vector) when:                           │
│   - Complex queries that need both semantic and relational │
│   - Most production RAG systems benefit from both │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. Hybrid Graph + Vector RAG

The most powerful pattern: use graphs for planning, vectors for actual retrieval:

```python
def hybrid_graph_vector_rag(query: str, vector_db, kg_db, llm_client) -> str:
    # Step 1: Use the knowledge graph to decompose the query
    sub_queries = kg_db.decompose(query)
    # Returns: ["pods on node-3", "services for those pods", "criticality"]

    # Step 2: For each sub-query, use vector retrieval
    all_chunks = []
    for sq in sub_queries:
        chunks = vector_db.query(embed(sq), top_k=3)
        all_chunks.extend(chunks)

    # Step 3: Deduplicate and re-rank
    unique_chunks = deduplicate_by_id(all_chunks)
    reranked = rerank(query, unique_chunks, top_k=5)

    # Step 4: Generate with combined context
    context = compress_context(query, reranked)
    return llm_client.generate(f"Context: {context}\n\nQuestion: {query}")
```

---

## Exercises

### Exercise 1: Graph vs Vector

For each query, would you use vector RAG, graph RAG, or hybrid?

1. "What does the PodDisruptionBudget spec look like?"
2. "Which services would be affected if the database pod fails?"
3. "How do I configure a HorizontalPodAutoscaler based on custom metrics?"

### Exercise 2: Entity Extraction

You have a Kubernetes event log. Design the entity types and relationships you would extract.

### Exercise 3: Multi-Hop Design

Design a 3-hop query that starts from a node failure and ends at business impact.

---

## Next Step

Continue to [multimodal-rag.md](./multimodal-rag.md) — RAG over images, diagrams, and mixed media.
