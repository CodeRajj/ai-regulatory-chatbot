"""
AI-Powered Regulatory Chatbot (RAG Pipeline)
Author: Rajvirsinh Rathod
Context: Built for Ernst & Young GIFT City — enables compliance teams to query
         IFSC regulations, RBI guidelines, and tax provisions in plain language.
Stack: FAISS vector search + Groq LLM inference + sentence-transformers
"""

import os
import json
import time
import textwrap
from pathlib import Path
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq


# ── CONFIG ───────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"        # fast, good for regulatory text
GROQ_MODEL  = "llama3-8b-8192"          # swap to llama3-70b for higher accuracy
TOP_K       = 5                          # chunks to retrieve per query
CHUNK_SIZE  = 400                        # characters per text chunk
CHUNK_OVERLAP = 80


# ── DEMO CORPUS ──────────────────────────────────────────────────────────────
# In production: replace with PDF extraction from actual regulatory docs.
# Use PyMuPDF or pdfplumber to extract text, then chunk below.
DEMO_CORPUS = [
    {
        "source": "IFSC_Regulations_2023",
        "text": "Units in the International Financial Services Centre (IFSC) at GIFT City may undertake financial services in currencies other than Indian Rupee. Banking units, insurance entities, and capital market intermediaries are permitted to operate under a unified regulator — the International Financial Services Centres Authority (IFSCA)."
    },
    {
        "source": "RBI_Guidelines_IFSC",
        "text": "As per RBI Master Direction on IFSC Banking Units (IBUs): IBUs are permitted to accept deposits from non-residents and entities in SEZs. Minimum capital requirement is USD 20 million. IBUs may offer derivatives, trade finance, and syndicated loans in foreign currency without prior RBI approval for each transaction."
    },
    {
        "source": "Tax_Provisions_GIFT",
        "text": "Units in GIFT IFSC are eligible for a 100% tax exemption on income for 10 consecutive years out of a 15-year block, as per Section 80LA of the Income Tax Act. Dividend income received by IFSC units from domestic companies is also exempt. MAT and surcharge provisions differ for IFSC entities."
    },
    {
        "source": "IFSCA_CircularQ12024",
        "text": "IFSCA Circular 2024: Fintech entities operating in the IFSC sandbox framework are now permitted to test cross-border payment solutions with real customers, subject to transaction limits of USD 200,000 per customer per month. Reporting obligations remain quarterly via the IFSCA digital portal."
    },
    {
        "source": "SEBI_IFSC_Regulations",
        "text": "SEBI (International Financial Services Centres) Guidelines 2015 as amended: Stock exchanges, clearing corporations, and depositories may set up in IFSC. Trading in foreign currency denominated securities is permitted. Foreign portfolio investors (FPIs) registered with IFSCA are exempt from domestic SEBI KYC norms."
    },
    {
        "source": "RBI_Guidelines_IFSC",
        "text": "IBUs are not permitted to open savings accounts for resident individuals. Current accounts for resident entities engaged in permissible transactions in foreign currency may be opened. IBUs must maintain a minimum liquidity coverage ratio (LCR) of 100% at all times."
    },
    {
        "source": "Tax_Provisions_GIFT",
        "text": "Transfer pricing rules apply to transactions between IFSC units and their domestic related parties. IFSC units must maintain arm's length pricing and file Form 3CEB. The Advance Pricing Agreement (APA) mechanism is available for certainty on transfer pricing positions."
    },
]


# ── TEXT CHUNKING ─────────────────────────────────────────────────────────────
def chunk_text(text: str, source: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append({"source": source, "text": text[start:end]})
        start += size - overlap
    return chunks


def build_corpus(docs: list[dict]) -> list[dict]:
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc['text'], doc['source']))
    return all_chunks


# ── VECTOR INDEX ──────────────────────────────────────────────────────────────
class RegulatoryIndex:
    def __init__(self):
        print("Loading embedding model...")
        self.encoder = SentenceTransformer(EMBED_MODEL)
        self.chunks: list[dict] = []
        self.index: Optional[faiss.IndexFlatIP] = None

    def build(self, corpus: list[dict]):
        self.chunks = corpus
        texts = [c['text'] for c in corpus]
        print(f"Encoding {len(texts)} chunks...")
        embeddings = self.encoder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # inner product = cosine sim on normalized vecs
        self.index.add(embeddings.astype('float32'))
        print(f"Index built: {self.index.ntotal} vectors, dim={dim}")

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_vec = self.encoder.encode([query], normalize_embeddings=True).astype('float32')
        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({**self.chunks[idx], "score": float(score)})
        return results

    def save(self, path: str = "regulatory_index"):
        Path(path).mkdir(exist_ok=True)
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/chunks.json", 'w') as f:
            json.dump(self.chunks, f, indent=2)
        print(f"Index saved to {path}/")

    def load(self, path: str = "regulatory_index"):
        self.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/chunks.json") as f:
            self.chunks = json.load(f)
        print(f"Index loaded: {self.index.ntotal} vectors")


# ── RAG PIPELINE ──────────────────────────────────────────────────────────────
class RegulatoryRAG:
    def __init__(self, index: RegulatoryIndex, groq_api_key: str = None):
        self.index = index
        api_key = groq_api_key or os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
        self.client = Groq(api_key=api_key)

    def _build_context(self, chunks: list[dict]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(f"[Source {i}: {c['source']} | Relevance: {c['score']:.2f}]\n{c['text']}")
        return "\n\n---\n\n".join(parts)

    def query(self, question: str, verbose: bool = True) -> dict:
        # Retrieve
        t0 = time.time()
        retrieved = self.index.search(question)
        retrieval_ms = (time.time() - t0) * 1000

        context = self._build_context(retrieved)

        system_prompt = """You are a regulatory compliance assistant for Ernst & Young GIFT City.
Answer questions about IFSC regulations, RBI guidelines, and tax provisions accurately and concisely.
Always cite your sources. If the context doesn't contain enough information to answer confidently, say so clearly.
Do not hallucinate regulations or figures. Format responses in clear, professional language."""

        user_prompt = f"""Context from regulatory documents:

{context}

---

Question: {question}

Please provide a precise, cited answer based only on the above context."""

        # Generate
        t1 = time.time()
        completion = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=600,
        )
        generation_ms = (time.time() - t1) * 1000
        answer = completion.choices[0].message.content

        result = {
            "question": question,
            "answer": answer,
            "sources": [c['source'] for c in retrieved],
            "latency_ms": {
                "retrieval": round(retrieval_ms, 1),
                "generation": round(generation_ms, 1),
                "total": round(retrieval_ms + generation_ms, 1)
            }
        }

        if verbose:
            print(f"\n{'='*60}")
            print(f"Q: {question}")
            print(f"{'='*60}")
            print(textwrap.fill(answer, width=70))
            print(f"\nSources: {', '.join(set(result['sources']))}")
            print(f"Latency: {result['latency_ms']['total']}ms total "
                  f"(retrieval: {result['latency_ms']['retrieval']}ms, "
                  f"LLM: {result['latency_ms']['generation']}ms)")

        return result


# ── DEMO / MAIN ───────────────────────────────────────────────────────────────
def demo_mode(index: RegulatoryIndex):
    """Run without Groq API — shows retrieved chunks only."""
    sample_queries = [
        "What is the minimum capital requirement for an IBU?",
        "Are IFSC units exempt from income tax?",
        "Can IBUs open savings accounts for residents?",
        "What are the rules for fintech sandbox participants?",
    ]
    print("\n── DEMO MODE (retrieval only — no LLM) ──────────────────────")
    for q in sample_queries:
        print(f"\nQ: {q}")
        results = index.search(q, top_k=2)
        for r in results:
            print(f"  [{r['source']} | score={r['score']:.3f}]")
            print(f"  {r['text'][:200]}...")


if __name__ == '__main__':
    # Build corpus and index
    corpus = build_corpus(DEMO_CORPUS)
    idx = RegulatoryIndex()
    idx.build(corpus)
    idx.save()

    # Check for Groq API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your-groq-api-key-here":
        print("\nNo GROQ_API_KEY found — running in demo (retrieval-only) mode.")
        print("Set GROQ_API_KEY env var to enable full RAG responses.\n")
        demo_mode(idx)
    else:
        rag = RegulatoryRAG(idx, groq_api_key=api_key)
        # Interactive loop
        print("\nRegulatory Chatbot ready. Type 'quit' to exit.\n")
        while True:
            question = input("Your question: ").strip()
            if question.lower() in ('quit', 'exit', 'q'):
                break
            if question:
                rag.query(question)
