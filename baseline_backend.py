"""Naive local retrieval baseline for sanity-checking Graphon.

Loads the same scenario corpus, chunks it into per-message text chunks, and
ranks chunks against the question with a small dependency-free TF-IDF cosine
scorer. Returns top-k chunks; the fixed LLM then answers from them using the
exact same prompt as the Graphon path, so differences reflect retrieval only.

This is intentionally simple. It is a floor, not a competitor.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from pathlib import Path

from data_loader import load_records, render_conversation
from graphon_backend import MemoryBackend
from schemas import BackendResult, RetrievedContext

logger = logging.getLogger("bfcl_baseline")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _TfIdfIndex:
    """Tiny in-memory TF-IDF cosine index over a list of text chunks."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self._tokenized = [_tokenize(c) for c in chunks]
        df: Counter[str] = Counter()
        for toks in self._tokenized:
            df.update(set(toks))
        n = max(1, len(chunks))
        self._idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        self._vectors = [self._vectorize(toks) for toks in self._tokenized]
        self._norms = [math.sqrt(sum(w * w for w in v.values())) for v in self._vectors]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        return {t: c * self._idf.get(t, 0.0) for t, c in tf.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_vec = self._vectorize(_tokenize(query))
        q_norm = math.sqrt(sum(w * w for w in q_vec.values()))
        if q_norm == 0:
            return []
        scored: list[tuple[int, float]] = []
        for i, vec in enumerate(self._vectors):
            if self._norms[i] == 0:
                continue
            dot = sum(w * vec.get(t, 0.0) for t, w in q_vec.items())
            if dot <= 0:
                continue
            scored.append((i, dot / (q_norm * self._norms[i])))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def _chunk_corpus(conversations: list[dict]) -> list[str]:
    """Split scenario conversations into per-message chunks with light context."""
    chunks: list[str] = []
    for conv in conversations:
        topic = conv.get("topic", "")
        rendered = render_conversation(conv)
        for line in rendered.splitlines():
            line = line.strip()
            if not line or line.startswith("## Conversation"):
                continue
            prefix = f"[{topic}] " if topic else ""
            chunks.append(f"{prefix}{line}")
    return chunks


class BaselineMemoryBackend(MemoryBackend):
    name = "baseline"

    def __init__(self, cfg: dict) -> None:
        self.default_k = int(cfg.get("graphon", {}).get("retrieval_k", 8))
        self._indexes: dict[str, _TfIdfIndex] = {}

    def setup_scenario(
        self, scenario: str, corpus_path: Path, force_reindex: bool = False
    ) -> None:
        if scenario in self._indexes and not force_reindex:
            return
        conversations = load_records(corpus_path)
        chunks = _chunk_corpus(conversations)
        self._indexes[scenario] = _TfIdfIndex(chunks)
        logger.info(
            "Baseline indexed scenario '%s': %d chunks from %d conversations",
            scenario,
            len(chunks),
            len(conversations),
        )

    def retrieve_or_answer(
        self, scenario: str, question: str, k: int = 8
    ) -> BackendResult:
        index = self._indexes.get(scenario)
        if index is None:
            return BackendResult(error=f"Baseline not set up for scenario '{scenario}'.")
        k = k or self.default_k
        t0 = time.time()
        hits = index.search(question, k)
        latency = time.time() - t0
        contexts = [
            RetrievedContext(
                text=index.chunks[i], score=score, source_ref=f"chunk_{i}"
            )
            for i, score in hits
        ]
        return BackendResult(contexts=contexts, latency_seconds=latency)
