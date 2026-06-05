---
title: "1A — Transformer Architecture"
description: Attention mechanism, self-attention, multi-head attention — the core of every modern LLM
author: darshan
created: 2026-06-05
tags: [stage-1, llm, transformers, attention, self-attention, multi-head]
---

# 1A — Transformer Architecture

**Module:** stage1/transformer-architecture.md  
**Goal:** Understand the transformer architecture — what it is, how attention works, and why it matters operationally.  
**Prerequisites:** stage0/neural-networks.md, stage0/embeddings.md

---

## 1. What Is a Transformer?

The **transformer** is the neural network architecture underlying every modern LLM. Introduced in the 2017 paper "Attention Is All You Need" by Google researchers, it replaced RNNs and LSTMs for sequence processing because it was faster, could handle longer sequences, and could capture long-range dependencies more effectively.

The key innovation: **self-attention** — the ability to look at all positions in a sequence simultaneously when processing any one position.

```
Before transformers (RNN):
  "The cat sat on the mat" → processes "cat" → "sat" → "mat" sequentially
  Problem: "mat" forgets what "cat" was doing

After transformers (self-attention):
  "The cat sat on the mat" → processes ALL words at once
  "mat" attends to "cat", "sat", "on" simultaneously
  Long-range dependencies are preserved
```

The transformer is just a stack of layers, each containing self-attention and a feedforward network. Modern LLMs (GPT-4, Claude, Llama) are essentially very deep stacks of transformer layers — 12 to 100+ layers.

---

## 2. Encoders vs Decoders: The Two Halves of the Original Transformer

The original 2017 transformer paper described an architecture with **two distinct halves**:

### The Encoder (Left Half)

The encoder reads the input sequence and converts it into a deep mathematical representation — a vector that captures meaning, relationships, and context. It processes the entire input in parallel via self-attention.

```
Input: "The cat sat on the mat"
       ↓
Encoder: processes ALL tokens simultaneously
       ↓
Output: rich contextualized representations [vec₁, vec₂, vec₃, vec₄, vec₅, vec₆]
```

The encoder is bidirectional — it sees the full context on both sides of every token. This makes it ideal for tasks where you need to understand the complete input: translation, classification, named entity recognition.

**Encoder-only models** (BERT, RoBERTa, DistilBERT) excel at understanding tasks:
- "Is this email spam?" → classification
- "What entities are in this document?" → NER
- "How does sentence A relate to sentence B?" → semantic similarity

### The Decoder (Right Half)

The decoder takes the encoder's representation and generates an output sequence, one token at a time. It processes outputs sequentially (autoregressively) — each token attends to all previous tokens but not future ones.

```
Input: [START]
 ↓
Decoder: generates "The" → "cat" → "sat" → ... → [END]
                ↓           ↓         ↓
           attends to attends to  attends to
           [START]      [START, [START,
 "The"]     "The",
 "cat"]
```

The decoder is unidirectional (causal) — it can only see what came before. This is exactly what you need for generation: predicting the next token based on everything before it.

### The Full Encoder-Decoder Transformer

The original transformer combined both:

```
Input: "The cat sat on the mat"
       ↓
Encoder (bidirectional) → [rich representations]
       ↓
Decoder (unidirectional) → "Le chat était assis sur le tapis"  (French translation)
```

Translation tasks need the encoder to understand the full source sentence, and the decoder to generate the target sentence token by token.

### Modern LLMs: Decoder-Only

Here's the key evolution: **generative LLMs like GPT, Claude, and Llama use only the decoder half**. They dropped the encoder entirely.

Why? Two reasons:

1. **The decoder can do both understanding AND generation.** With enough scale, a large enough decoder-only model understands language just as well as an encoder-decoder model — and then can generate from that understanding without needing a separate encoder.

2. **Simpler architecture, better scaling.** One half instead of two means simpler engineering, and the research community poured all effort into scaling decoders (leading to GPT-2, GPT-3, and beyond).

```
┌─────────────────────────────────────────────────────────────┐
│ Encoder-Decoder (original):                                 │
│   Input → Encoder → Decoder → Output                        │
│   Used for: translation, seq2seq tasks │
│   Examples: original Transformer, T5, BART                  │
│                                                              │
│ Decoder-Only (modern generative LLMs): │
│   Input → Decoder → Output │
│   Used for: text generation, conversation │
│   Examples: GPT-4, Claude, Llama, Mistral, Gemini │
└─────────────────────────────────────────────────────────────┘
```

**The practical implication for you:** When someone says "the model has a context window," they're talking about the decoder's context — the tokens it can attend to when generating. Encoder-only models (BERT) don't have generative context windows in the same sense.

---

## 3. Self-Attention: The Core Innovation

Self-attention lets every token in a sequence "look at" every other token to decide how much to weight their information.

For each token, you compute a **weighted sum** of all other tokens' representations, where the weights are determined by how relevant each token is to the current one.

```
Input tokens: [The, cat, sat, on, the, mat]
Processing "sat":
  How much does "sat" care about each other token?
  ─────────────────────────────────────────────
  "sat" → "cat":  0.7  (cat is the subject)
  "sat" → "sat":  0.1  (self, minimal)
  "sat" → "on":   0.2  (preposition relation)
  "sat" → "mat":  0.4  (location)
  "sat" → "The":  0.0  (irrelevant)

  New representation of "sat" = weighted combination of all token embeddings
```

The weights (0.7, 0.1, 0.2, 0.4, 0.0) are learned — the model learns what "matters" in context.

---

## 4. Queries, Keys, and Values (QKV)

The mechanism behind self-attention uses three learned projections per token:

| Projection | Role | Analogy |
|-----------|------|---------|
| **Query (Q)** | What am I looking for? | Your search query |
| **Key (K)** | What do I contain? | Document keywords |
| **Value (V)** | What information do I hold? | Document content |

Attention score between token A and token B:

```
score = dot_product(Query_A, Key_B) / √(d_k)
weight = softmax(score)
output = Σ(weight_i × Value_i)
```

The dot product between Query_A and Key_B measures how much token B's "content" matches what token A is "looking for." Softmax normalizes into weights that sum to 1.

**Why divide by √(d_k)?** Prevents the dot product from growing too large in high-dimensional spaces, which would make softmax saturate (all weights near 0 except one).

```
Token "sat" processing:
  Query("sat") = what am I looking for? → "what is related to sat?"
  Key("cat")   = I contain → "subject, cat entity"
  Score = Query("sat") · Key("cat") → high score → "sat" attends to "cat"
```

---

## 5. Multi-Head Attention

A single attention head captures one type of relationship. **Multi-head attention** runs several attention heads in parallel, each with different QKV projections, then concatenates their outputs.

```
One attention head might learn: subject-verb relationships
  "sat" attends to "cat"

Another attention head might learn: syntactic dependencies
  "sat" attends to "on"

Another might learn: semantic similarity
  "sat" attends to "mat" (spatial context)

All heads run simultaneously → richer representation
```

```
MultiHead(Q, K, V) = Concat(head_1, head_2, ..., head_h) × W_O
  where head_i = Attention(Q × W_Q^i, K × W_K^i, V × W_V^i)
```

GPT-3 (175B parameters) uses 96 attention heads. More heads = more relationship types captured = richer understanding.

---

## 6. Feedforward Networks (FFN)

Each transformer layer also contains a **feedforward network** — a simple two-layer network that processes each token independently:

```
Token embedding → Linear(transform to hidden dim) → ReLU → Linear(transform back) → Output
```

Despite being "simple," the FFN contains about 2/3 of the parameters in a transformer layer. It's where the model stores knowledge — each FFN neuron can be thought of as "a fact" learned during training.

The attention and FFN run in sequence within each layer:

```
Layer N:
  Input → Self-Attention → Add & Norm → FFN → Add & Norm → Output
                     ↓                    ↓
              residual connection    residual connection
```

**Add & Norm** is a residual connection + layer normalization — standard tricks that make deep networks trainable.

---

## 7. The Stack: Layer After Layer

A modern LLM is a stack of transformer layers — the output of layer N becomes the input to layer N+1.

```
Token IDs → Embedding Layer → Layer 1 → Layer 2 → ... → Layer N → Output projection
                ↓
        Positional Encoding (added to embed)
```

- **GPT-2**: 12 layers, 768-dimensional embeddings
- **GPT-3**: 96 layers, 12,288-dimensional embeddings
- **Llama 3.1 405B**: 126 layers, 128×128 head dimension

Each layer progressively transforms token representations, building up from surface-level patterns (word forms) to deep semantics (relationships, reasoning).

---

## 8. Positional Encoding: Giving Order to Attention

Attention is **permutation invariant** — it treats "[A, B, C]" the same as "[C, B, A]" because it has no built-in notion of position. **Positional encoding** injects position information.

Modern LLMs use **Rotary Positional Encoding (RoPE)** — rotates the query and key vectors by an amount proportional to position. This lets the model know token 5 is after token 3, without adding a learned positional vector.

```
Without positional encoding:
  "dog bites man" → same as → "man bites dog"

With positional encoding:
  "dog[3] bites[4] man[5]" → "man[5] bites[4] dog[3]"
  Positions are preserved, meaning changes
```

---

## 9. The DevOps Mental Bridge

| Transformer Component | DevOps Equivalent |
|---------------------|------------------|
| Self-attention | A service that can call every other service simultaneously |
| QKV projections | Indexed lookup tables (query = search, key = index, value = content) |
| Multi-head attention | Multiple specialized processing pipelines running in parallel |
| FFN | The "brain" — stores learned knowledge |
| Residual connection | Bypass path (like a failover route) |
| Layer normalization | Standardization step (like normalizing logs) |
| Positional encoding | Message ordering in a queue |
| Deeper stack = more layers | More processing passes = more complex reasoning |

---

## Exercises

### Exercise 1: Attention Intuition

Why is self-attention better than processing tokens sequentially (like an RNN)?

### Exercise 2: QKV Analogy

Explain the Query/Key/Value analogy using a web search engine as an example.

### Exercise 3: Parameter Count Intuition

GPT-3 has 96 layers and ~175B parameters total. A colleague says: "Most of those parameters are in the attention layers."

Is this true? How would you reason about it?

Hint: FFN layers contain ~2/3 of parameters in each layer. 96 layers × mostly FFN params = majority in FFN, not attention.

### Exercise 4: Encoder vs Decoder

For each model, identify whether it's primarily encoder-based, decoder-based, or encoder-decoder:

1. BERT (Google, 2018) — designed for classification and NER tasks
2. GPT-4 — conversational AI that generates text
3. T5 (Google) — converts all NLP tasks into text-to-text format
4. Llama 3 — open-source generative model
5. CLIP (OpenAI) — image-text alignment for vision tasks

---

## Next Step

Continue to [next-token-prediction.md](./next-token-prediction.md) — how LLMs generate text, one token at a time.
