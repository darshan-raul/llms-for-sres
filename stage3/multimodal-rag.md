---
title: "3I — Multimodal RAG"
description: RAG over images, diagrams, and mixed media — CLIP, vision encoders, and chart understanding
author: darshan
created: 2026-06-05
tags: [stage-3, rag, multimodal, clip, vision, image-embedding, chart-understanding]
---

# 3I — Multimodal RAG

**Module:** stage3/multimodal-rag.md  
**Goal:** Extend RAG beyond text — retrieving and reasoning over images, diagrams, and mixed media.  
**Prerequisites:** stage3/knowledge-graphs-rag.md

---

## 1. Beyond Text: The Multimodal RAG Problem

Most Kubernetes documentation contains:
- YAML manifests (text)
- Architecture diagrams (images)
- Metrics charts (images + data)
- Log excerpts (text)
- Command output (text)

Pure text RAG ignores the images. **Multimodal RAG** retrieves and reasons over all of it.

```
Text RAG:     Query → Embed(text) → Retrieve(text) → Generate
Multimodal:  Query → Embed(text) + Embed(image) → Retrieve(text + image) → Generate
```

---

## 2. How Multimodal Embeddings Work

**CLIP (Contrastive Language-Image Pre-training)** from OpenAI learns to align images and text in the same vector space:

```python
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Embed an image
image = Image.open("kubernetes-architecture.png")
image_input = processor(images=image, return_tensors="pt")
image_embedding = model.get_image_features(**image_input)

# Embed text
text_input = processor(text="Kubernetes cluster architecture with control plane", return_tensors="pt")
text_embedding = model.get_text_features(**text_input)

# They're in the same space — cosine similarity works
similarity = torch.cosine_similarity(image_embedding, text_embedding)
```

Now "Kubernetes architecture diagram" and the actual diagram image have high similarity — you can retrieve images with text queries.

---

## 3. Multimodal RAG Architectures

### Architecture1: CLIP + Text Index (Simplest)

```python
def multimodal_rag_clip(query: str, vector_db, image_db, llm_client) -> str:
    # 1. Embed query as text
    query_emb = embed(query)

    # 2. Retrieve from both text and image indexes
    text_results = vector_db.query(query_emb, top_k=5)
    image_results = image_db.query(query_emb, top_k=3)  # CLIP embeddings

    # 3. Build context with both
    context_parts = []
    for r in text_results:
        context_parts.append({"type": "text", "content": r["text"]})
    for r in image_results:
        context_parts.append({
            "type": "image",
            "content": r["description"],  # alt text or generated description
            "image_path": r["image_path"]
        })

    # 4. Generate with mixed context
    prompt = build_multimodal_prompt(query, context_parts)
    return llm_client.generate(prompt)
```

### Architecture 2: Native Multimodal Models (GPT-4V, Claude, Llama)

```python
from openai import OpenAI
client = OpenAI()

def multimodal_rag_native(query: str, image_paths: list, llm_client) -> str:
    """
    Use GPT-4V or Claude to reason over images directly.
    Images are passed to the vision model, not embedded.
    """
    content = [{"type": "text", "text": query}]

    for img_path in image_paths:
        # Encode image as base64 for API
        with open(img_path, "rb") as f:
            import base64
            img_data = base64.b64encode(f.read()).decode()

        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img_data}"
            }
        })

    response = client.chat.completions.create(
        model="gpt-4o",  # gpt-4o has vision capabilities
        messages=[{"role": "user", "content": content}]
    )

    return response.choices[0].message.content
```

---

## 4. Processing Documents with Images

### Extract Text + Images from PDFs

```python
import pymupdf  # PyMuPDF

def extract_pdf_content(pdf_path: str) -> list:
    """Extract text and images from a PDF."""
    content = []
    doc = pymupdf.open(pdf_path)

    for page_num, page in enumerate(doc):
        # Extract text
        text = page.get_text()
        if text.strip():
            content.append({"type": "text", "page": page_num, "content": text})

        # Extract images
        for img_index, img in enumerate(page.get_images()):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            # Save image
            img_path = f"/tmp/page{page_num}_img{img_index}.{image_ext}"
            with open(img_path, "wb") as f:
                f.write(image_bytes)

            content.append({
                "type": "image",
                "page": page_num,
                "image_path": img_path,
                "bbox": img[1:]  # bounding box on page
            })

    return content
```

### Generate Descriptions for Images

```python
def describe_image(image_path: str, llm_client) -> str:
    """Use vision model to generate a description of an image."""
    with open(image_path, "rb") as f:
        import base64
        img_data = base64.b64encode(f.read()).decode()

    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in2-3 sentences. "
 "Focus on what it shows in the context of technical documentation."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}}
            ]
        }]
    )
    return response.choices[0].message.content
```

---

## 5. Handling Architecture Diagrams

Architecture diagrams are the most valuable images in Kubernetes docs:

```python
def extract_architecture_from_diagram(image_path: str, llm_client) -> dict:
    """
    Extract structured information from an architecture diagram.
    Returns entities and relationships.
    """
    with open(image_path, "rb") as f:
        import base64
        img_data = base64.b64encode(f.read()).decode()

    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": """Extract the architecture components and their
relationships from this diagram. Return a JSON object with:
- "components": list of {name, type, description}
- "relationships": list of {from, to, relationship_type}

Diagram:"""},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}}
            ]
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)
```

This lets you build a knowledge graph from diagram images.

---

## 6. Handling Metrics Charts

```python
def extract_chart_data(image_path: str, llm_client) -> dict:
    """
    Extract the data and insights from a metrics chart image.
    """
    with open(image_path, "rb") as f:
        import base64
        img_data = base64.b64encode(f.read()).decode()

    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": """Extract the data from this chart.
Return a JSON object with:
- "title": what the chart shows
- "x_axis": what the x-axis represents
- "y_axis": what the y-axis represents
- "data_points": array of {x, y, label} if available
- "insights":2-3 sentence summary of what the chart shows

Chart:"""},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}}
            ]
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)
```

Store the extracted data as structured metadata alongside the image.

---

## 7. Multimodal RAG Pipeline

```python
def full_multimodal_rag(query: str, documents: list, vector_db, image_db, llm_client) -> str:
    # Step 1: Process documents (text + images)
    all_content = []
    for doc in documents:
        if doc["type"] == "pdf":
            content = extract_pdf_content(doc["path"])
        elif doc["type"] == "markdown":
            content = extract_markdown(doc["path"])
        else:
            content = [{"type": "text", "content": doc["content"]}]

        for item in content:
            if item["type"] == "text":
                # Embed and index text
                emb = embed(item["content"])
                vector_db.upsert({"id": item["id"], "text": item["content"], "embedding": emb})
            elif item["type"] == "image":
                # Generate description
                description = describe_image(item["image_path"], llm_client)
                # CLIP-embed description for retrieval
                img_emb = clip_embed(description)
                # Store image + description
                image_db.upsert({
                    "id": item["id"],
                    "description": description,
                    "image_path": item["image_path"],
                    "embedding": img_emb
                })

    # Step 2: Retrieve
    query_emb = embed(query)
    text_results = vector_db.query(query_emb, top_k=5)
    image_results = image_db.query(query_emb, top_k=3)

    # Step 3: Generate with all context
    context = build_multimodal_context(text_results, image_results)
    return llm_client.generate(f"Context: {context}\n\nQuestion: {query}")
```

---

## Exercises

### Exercise 1: Architecture Decision

For each scenario, which multimodal approach would you use?

1. Kubernetes architecture diagram in a PDF — you need to answer questions about component relationships.
2. Metrics chart showing pod CPU usage over time — you need to extract the data points.
3. Screenshot of a kubectl error message — you need to diagnose the error.

### Exercise 2: CLIP vs Native Vision

What are the trade-offs between using CLIP embeddings for image retrieval vs passing images directly to a vision-capable LLM?

### Exercise 3: Pipeline Design

Design a multimodal RAG pipeline for a Kubernetes documentation site that includes:
- Architecture diagrams (PNG)
- Metrics charts (PNG)
- YAML code blocks (text)
- API reference pages (text)

---

## Next Step

Stage 3 complete. Move to [stage4/README.md](../stage4/README.md) to start Stage 4 — Agentic AI.
