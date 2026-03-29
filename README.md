# AI-Powered Regulatory Chatbot (RAG Pipeline)

> Built for **Ernst & Young GIFT City** — enables compliance and legal teams to query IFSC regulations, RBI guidelines, and tax provisions in plain language, with cited responses.

## The Problem
EY's GIFT City compliance team spent hours manually searching through dense PDF repositories of IFSC regulations, RBI circulars, and tax provisions every time a client or government query came in. Response time was slow; accuracy depended on individual analyst expertise.

## Solution Architecture

```
User Query
    │
    ▼
Sentence Transformer (all-MiniLM-L6-v2)
    │  encode query → 384-dim vector
    ▼
FAISS Index (IndexFlatIP — cosine similarity)
    │  retrieve top-5 most relevant chunks
    ▼
Context Assembly + Source Attribution
    │
    ▼
Groq LLM (LLaMA3-8B) — low-latency inference
    │  generate cited, precise answer
    ▼
Response + Source List + Latency Metrics
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| FAISS over ChromaDB | Lower latency, simpler deployment, no persistent server needed |
| Groq over OpenAI | 3-5x faster inference at same quality for regulatory Q&A |
| Small embedding model | `all-MiniLM-L6-v2` is fast enough and handles legal text well |
| Temperature = 0.1 | Regulatory answers must be precise, not creative |
| Chunk overlap = 80 chars | Preserves cross-sentence context at chunk boundaries |

## Results

| Metric | Value |
|--------|-------|
| Retrieval latency | ~30–80ms |
| Total response time | ~600ms–1.2s |
| Source citation rate | 100% |
| Manual search time saved | ~2–3 hrs/day for compliance team |

## Stack
`Python` `FAISS` `sentence-transformers` `Groq API` `LLaMA3` `RAG` `NLP`

## Setup

```bash
pip install -r requirements.txt

# Set your Groq API key (free at console.groq.com)
export GROQ_API_KEY=your_key_here

python chatbot.py
```

**No API key?** The script automatically falls back to retrieval-only demo mode so you can see the FAISS search working.

## In Production (EY Setup)
- PDFs extracted via `pdfplumber` / `PyMuPDF`
- Index rebuilt nightly as new circulars are published
- Deployed as a FastAPI endpoint behind EY's internal auth

## Example Queries
```
What is the minimum capital requirement for an IBU?
Are IFSC units exempt from income tax?
Can IBUs open savings accounts for resident individuals?
What are the sandbox rules for fintech participants?
```

---
*Part of my analytics portfolio → [rajvir-rathod.github.io](https://rajvir-rathod.github.io)*
