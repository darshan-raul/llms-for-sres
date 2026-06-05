---
title: "6D — Multimodal LLM Applications"
description: Building applications that see, hear, and understand beyond text — vision, audio, and document understanding
author: darshan
created: 2026-06-05
tags: [stage-6, llm-app, multimodal, vision, gpt-4v, claude-vision, image-understanding, audio]
---

# 6D — Multimodal LLM Applications

**Module:** stage6/multimodal-llm-apps.md  
**Goal:** Build LLM applications that process images, documents, audio, and video — not just text.  
**Prerequisites:** stage6/ui-patterns.md

---

## 1. What Is Multimodal?

Multimodal LLMs can understand multiple types of input:

```
┌─────────────────────────────────────────────────────────────┐
│ MODALITY TYPES                                              │
│                                                             │
│  TEXT     → Standard text input/output                      │
│  IMAGES   → Screenshots, charts, diagrams, photos          │
│  AUDIO    → Speech, sound effects, music                   │
│  VIDEO    → Frame sequences, motion, temporal patterns     │
│  DOCUMENTS → PDFs, PPTX, DOCX with mixed content          │
│  CODE     → Source files, structured data formats          │
└─────────────────────────────────────────────────────────────┘
```

For DevOps/SRE: the most useful modalities are images (dashboards, screenshots), documents (logs, configs), and potentially audio (alert sounds).

---

## 2. Vision-Enabled LLM APIs

The main providers:

```python
# OpenAI GPT-4V
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What does this Kubernetes dashboard show?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/dashboard.png"}}
        ]
    }]
)

# Anthropic Claude (via messages API)
response = anthropic.messages.create(
    model="claude-3-5-sonnet-20240620",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Analyze this error screenshot"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64_image}}
        ]
    }]
)

# Google Gemini
gemini_model = genai.GenerativeModel('gemini-1.5-flash')
response = gemini_model.generate_content([
    "What alerts are firing in this dashboard?",
    {"mime_type": "image/jpeg", "data": image_bytes}
])
```

---

## 3. Use Cases for DevOps/SRE

### Dashboard Analysis

```python
def analyze_dashboard_image(image_bytes: bytes) -> str:
    """
    Analyze a Kubernetes dashboard screenshot and summarize the state.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": """You are a Kubernetes SRE analyzing a cluster dashboard.
Identify:
1. Any pods in CrashLoopBackOff or Error state
2. High resource usage (CPU/memory)
3. Any failed deployments or daemonsets
4. PersistentVolume claims in pending state
5. Any other concerning patterns"""},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64encode(image_bytes).decode()}"}}
            ]
        }]
    )
    return response.choices[0].message.content
```

### Log File Analysis

```python
def analyze_error_log_image(image_bytes: bytes) -> str:
    """
    Analyze a screenshot of log output.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract all error messages and suggest fixes for each."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64encode(image_bytes).decode()}"}}
            ]
        }]
    )
    return response.choices[0].message.content
```

### Architecture Diagram Understanding

```python
def analyze_architecture_diagram(image_bytes: bytes) -> dict:
    """
    Parse an architecture diagram and extract the components and connections.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": """Extract all components, services, and connections from this architecture diagram.
Return a JSON object with:
{
  "components": [{"name": "...", "type": "...", "description": "..."}],
  "connections": [{"from": "...", "to": "...", "protocol": "..."}],
  "potential_issues": ["..."]
}"""},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64encode(image_bytes).decode()}"}}
            ]
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)
```

---

## 4. Handling Images in RAG

Multimodal embeddings for retrieval:

```python
# Store images with text descriptions
class MultimodalRAG:
    """
    RAG system that handles images and text.
    """
    def __init__(self):
        self.vector_db = VectorDB()
        self.image_model = MultimodalEmbeddingModel()

    def index_document(self, doc: Document):
        """
        Index a document with mixed content (text + images).
        """
        chunks = self.chunker.chunk(doc.content)

        for chunk in chunks:
            if chunk.type == "text":
                embedding = self.text_embedder.embed(chunk.text)
            elif chunk.type == "image":
                # Generate description and embed
                description = self.vlm.describe(chunk.image)
                embedding = self.text_embedder.embed(description)

            self.vector_db.upsert({
                "id": chunk.id,
                "embedding": embedding,
                "text": chunk.text or description,
                "metadata": chunk.metadata
            })

    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]:
        """
        Retrieve relevant chunks for a text query.
        """
        query_embedding = self.text_embedder.embed(query)
        results = self.vector_db.query(query_embedding, top_k=top_k)
        return results
```

---

## 5. PDF and Document Understanding

Extract and understand structured documents:

```python
import pymupdf  # PyMuPDF for PDF extraction

def extract_pdf_content(pdf_path: str) -> list[dict]:
    """
    Extract text and images from a PDF.
    """
    doc = pymupdf.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc):
        # Extract text
        text = page.get_text()

        # Extract images
        images = []
        for img_index, img in enumerate(page.get_images()):
            xref = img[0]
            base_image = doc.extract_image(xref)
            images.append({
                "index": img_index,
                "bytes": base_image["image"],
                "ext": base_image["ext"]
            })

        pages.append({
            "page_num": page_num,
            "text": text,
            "images": images
        })

    return pages

def analyze_pdf_with_vlm(pdf_path: str, query: str) -> str:
    """
    Analyze a PDF by converting pages to images and using VLM.
    """
    pages = extract_pdf_content(pdf_path)

    content = [{"type": "text", "text": f"Document with {len(pages)} pages. Query: {query}"}]

    for page in pages[:5]:  # Limit to first 5 pages to manage cost
        if page["images"]:
            # Use first image
            img_bytes = page["images"][0]["bytes"]
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64encode(img_bytes).decode()}"}
            })

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": content}]
    )

    return response.choices[0].message.content
```

---

## 6. Streaming Multipart Responses

Multimodal responses often return text + structured data:

```python
def analyze_infrastructure_image(image_bytes: bytes) -> dict:
    """
    Analyze infrastructure diagram and return structured response.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": """Analyze this infrastructure diagram.
Return a JSON object with:
{
  "summary": "one sentence summary",
  "components": ["list of components"],
  "connections": ["list of connections"],
  "health_check_recommendations": ["..."]
}"""},
                {"type": "image_url", {"url": f"data:image/png;base64,{b64encode(image_bytes).decode()}"}}
            ]
        }],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)
```

---

## Exercises

### Exercise 1: Dashboard Analysis Pipeline

Design a pipeline that:
1. Takes a screenshot of a Kubernetes dashboard
2. Uses VLM to analyze it
3. Extracts structured findings
4. Creates Jira tickets for issues found

### Exercise 2: Image vs Text Embedding

When would you use a VLM to generate an embedding for an image vs just describing the image with a VLM and embedding the description?

### Exercise 3: Multimodal RAG

Design a RAG system for a runbook repository that contains both text and screenshots of expected UI states.

---

## Next Step

Continue to [evaluation-of-llm-apps.md](./evaluation-of-llm-apps.md) — measuring LLM application quality, automated evals, and user feedback.
