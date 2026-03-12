"""
services/rag.py
===============
RAG pipeline for SlideMentor:
- Chunking strategy (sentence + semantic boundaries)
- In-memory vector store with cosine similarity (no external DB needed)
- Embedding via Groq's llama or sentence-transformers fallback
- Cache layer: SHA-256 keyed, LRU-style eviction
- Metrics: latency, token usage, cache hit rate
"""

import hashlib
import time
import math
import re
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("slidementor.rag")

# ─── Metrics ──────────────────────────────────────────────────────────────────

@dataclass
class RequestMetrics:
    endpoint: str
    latency_ms: float
    tokens_used: int
    cache_hit: bool
    page_number: int = 0
    chunk_count: int = 0
    retrieved_chunks: int = 0
    timestamp: float = field(default_factory=time.time)

class MetricsStore:
    def __init__(self, max_entries: int = 500):
        self.entries: list[RequestMetrics] = []
        self.max_entries = max_entries
        self._total_requests = 0
        self._cache_hits = 0
        self._total_latency_ms = 0.0
        self._total_tokens = 0

    def record(self, m: RequestMetrics):
        self.entries.append(m)
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)
        self._total_requests += 1
        if m.cache_hit:
            self._cache_hits += 1
        self._total_latency_ms += m.latency_ms
        self._total_tokens += m.tokens_used

    def summary(self) -> dict:
        n = self._total_requests
        if n == 0:
            return {"total_requests": 0}
        recent = self.entries[-20:]
        recent_latencies = [e.latency_ms for e in recent]
        return {
            "total_requests": n,
            "cache_hit_rate": round(self._cache_hits / n, 3),
            "avg_latency_ms": round(self._total_latency_ms / n, 1),
            "p95_latency_ms": round(sorted(recent_latencies)[int(len(recent_latencies) * 0.95)] if recent_latencies else 0, 1),
            "total_tokens_used": self._total_tokens,
            "avg_tokens_per_request": round(self._total_tokens / n, 1),
            "recent_requests": [
                {
                    "endpoint": e.endpoint,
                    "latency_ms": round(e.latency_ms, 1),
                    "cache_hit": e.cache_hit,
                    "tokens": e.tokens_used,
                    "page": e.page_number,
                }
                for e in reversed(recent[-10:])
            ],
        }

# Global metrics store
metrics = MetricsStore()


# ─── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """
    Split text into overlapping chunks respecting sentence boundaries.
    chunk_size: target chars per chunk
    overlap: chars of overlap between consecutive chunks
    """
    if not text or len(text) < chunk_size:
        return [text] if text.strip() else []

    # Split on sentence boundaries first
    sentence_endings = re.compile(r'(?<=[.!?])\s+')
    sentences = sentence_endings.split(text.strip())

    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) <= chunk_size:
            current += (" " if current else "") + sentence
        else:
            if current:
                chunks.append(current.strip())
            # Start new chunk with overlap from previous
            if chunks:
                overlap_text = chunks[-1][-overlap:] if len(chunks[-1]) > overlap else chunks[-1]
                current = overlap_text + " " + sentence
            else:
                current = sentence

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c.strip()) > 20]


def chunk_pdf_pages(pages: list[dict], chunk_size: int = 400, overlap: int = 80) -> list[dict]:
    """
    Chunk all PDF pages and attach metadata.
    Returns list of {chunk_id, page, chunk_index, text, char_count}
    """
    all_chunks = []
    for page in pages:
        text = page.get("text", "")
        if not text.strip():
            continue
        page_chunks = chunk_text(text, chunk_size, overlap)
        for i, chunk in enumerate(page_chunks):
            all_chunks.append({
                "chunk_id": f"p{page['page']}_c{i}",
                "page": page["page"],
                "chunk_index": i,
                "text": chunk,
                "char_count": len(chunk),
                "has_images": page.get("has_images", False),
            })
    return all_chunks


# ─── Simple TF-IDF Vector Store (no external deps) ───────────────────────────

class TFIDFVectorStore:
    """
    Lightweight in-memory vector store using TF-IDF cosine similarity.
    No numpy/sklearn required — pure Python.
    Good enough for slide retrieval (< 200 chunks typical).
    """

    def __init__(self):
        self.chunks: list[dict] = []
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        tokens = text.split()
        # Remove very short tokens
        return [t for t in tokens if len(t) > 2]

    def _tf(self, tokens: list[str]) -> dict[str, float]:
        tf = {}
        total = len(tokens) or 1
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        return {k: v / total for k, v in tf.items()}

    def build(self, chunks: list[dict]):
        self.chunks = chunks
        # Build IDF
        doc_freq: dict[str, int] = {}
        tokenized = []
        for chunk in chunks:
            tokens = set(self._tokenize(chunk["text"]))
            tokenized.append(tokens)
            for t in tokens:
                doc_freq[t] = doc_freq.get(t, 0) + 1

        n = len(chunks) or 1
        self.idf = {
            t: math.log((n + 1) / (df + 1)) + 1
            for t, df in doc_freq.items()
        }

        # Build TF-IDF vectors
        self.vectors = []
        for chunk in chunks:
            tokens = self._tokenize(chunk["text"])
            tf = self._tf(tokens)
            vec = {t: tf_val * self.idf.get(t, 1.0) for t, tf_val in tf.items()}
            self.vectors.append(vec)

    def _cosine(self, a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a.keys()) & set(b.keys())
        if not common:
            return 0.0
        dot = sum(a[k] * b[k] for k in common)
        mag_a = math.sqrt(sum(v * v for v in a.values()))
        mag_b = math.sqrt(sum(v * v for v in b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def search(self, query: str, top_k: int = 5, page_filter: Optional[int] = None) -> list[dict]:
        if not self.chunks:
            return []
        tokens = self._tokenize(query)
        tf = self._tf(tokens)
        q_vec = {t: tf_val * self.idf.get(t, 1.0) for t, tf_val in tf.items()}

        scored = []
        for i, (chunk, vec) in enumerate(zip(self.chunks, self.vectors)):
            if page_filter is not None and chunk["page"] != page_filter:
                continue
            score = self._cosine(q_vec, vec)
            scored.append((score, i, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {**chunk, "similarity_score": round(score, 4)}
            for score, _, chunk in scored[:top_k]
            if score > 0.01
        ]


# ─── Response Cache ────────────────────────────────────────────────────────────

class ResponseCache:
    """SHA-256 keyed LRU cache for explanation responses."""

    def __init__(self, max_size: int = 100):
        self._store: OrderedDict[str, dict] = OrderedDict()
        self.max_size = max_size
        self._hits = 0
        self._misses = 0

    def _key(self, text: str, mode: str, page: int) -> str:
        raw = f"{mode}:{page}:{text[:500]}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, text: str, mode: str, page: int) -> Optional[dict]:
        key = self._key(text, mode, page)
        if key in self._store:
            self._store.move_to_end(key)
            self._hits += 1
            cached = dict(self._store[key])
            cached["_cache_hit"] = True
            return cached
        self._misses += 1
        return None

    def set(self, text: str, mode: str, page: int, value: dict):
        key = self._key(text, mode, page)
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return round(self._hits / total, 3) if total else 0.0

    @property
    def size(self) -> int:
        return len(self._store)


# ─── Singletons ───────────────────────────────────────────────────────────────

response_cache = ResponseCache(max_size=100)
vector_store = TFIDFVectorStore()
_current_pdf_chunks: list[dict] = []


def index_pdf(pages: list[dict]):
    """Call after PDF extraction to build the vector index."""
    global _current_pdf_chunks
    _current_pdf_chunks = chunk_pdf_pages(pages)
    vector_store.build(_current_pdf_chunks)
    logger.info(f"Indexed {len(_current_pdf_chunks)} chunks from {len(pages)} pages")


def retrieve_context(query: str, top_k: int = 4, page_hint: Optional[int] = None) -> str:
    """
    Retrieve most relevant chunks for a query.
    page_hint: if set, boost results from that page.
    Returns concatenated context string.
    """
    if not _current_pdf_chunks:
        return ""

    results = vector_store.search(query, top_k=top_k * 2)

    # Boost page_hint results
    if page_hint:
        page_results = [r for r in results if r["page"] == page_hint]
        other_results = [r for r in results if r["page"] != page_hint]
        results = (page_results + other_results)[:top_k]
    else:
        results = results[:top_k]

    if not results:
        return ""

    context_parts = []
    for r in results:
        context_parts.append(f"[Page {r['page']}] {r['text']}")

    return "\n\n".join(context_parts)


def get_chunk_stats() -> dict:
    return {
        "total_chunks": len(_current_pdf_chunks),
        "cache_size": response_cache.size,
        "cache_hit_rate": response_cache.hit_rate,
        "indexed": len(_current_pdf_chunks) > 0,
    }