"""Shared dataclasses for the BFCL V4 Memory -> Graphon evaluation harness.

These models are intentionally plain dataclasses (no Pydantic dependency) so the
harness stays lightweight and easy to serialize to JSON/CSV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryTestCase:
    """One BFCL V4 Memory question, normalized from BFCL_v4_memory.json."""

    id: str
    scenario: str
    question: str
    raw_question: Any
    involved_classes: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


@dataclass
class RetrievedContext:
    """A single retrieved chunk/source, backend-agnostic."""

    text: str
    score: float | None = None
    source_ref: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class BackendResult:
    """Result of asking a memory backend about one question.

    A backend either returns a final ``answer`` (Graphon's ``query_group`` does),
    a list of ``contexts`` (both Graphon sources and the baseline do), or both.
    The CLI decides which to turn into the candidate answer based on the
    configured answer mode.
    """

    contexts: list[RetrievedContext] = field(default_factory=list)
    answer: str | None = None
    raw: Any = None
    latency_seconds: float = 0.0
    group_id: str | None = None
    error: str | None = None

    @property
    def context_text(self) -> str:
        return "\n\n---\n\n".join(c.text for c in self.contexts if c.text)

    @property
    def context_chars(self) -> int:
        return sum(len(c.text) for c in self.contexts)

    @property
    def num_contexts(self) -> int:
        return len(self.contexts)


# Backwards-friendly alias: the spec names Graphon's result GraphonResult.
GraphonResult = BackendResult


@dataclass
class EvalResult:
    """Outcome of scoring one predicted answer against the answer key."""

    test_id: str
    scenario: str
    passed: bool
    score: float
    predicted_answer: str
    expected_answer: Any
    match_type: str
    details: dict = field(default_factory=dict)


@dataclass
class CaseMetrics:
    """Everything recorded for one (test case, backend) evaluation."""

    test_id: str
    scenario: str
    backend: str
    question: str
    predicted_answer: str
    expected_answer: Any
    passed: bool
    score: float
    match_type: str
    retrieval_latency_seconds: float = 0.0
    model_latency_seconds: float = 0.0
    total_latency_seconds: float = 0.0
    retrieved_context_chars: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_total_tokens: int = 0
    number_of_retrieved_contexts: int = 0
    graphon_group_id: str | None = None
    answer_mode: str | None = None
    error: str | None = None

    def to_row(self) -> dict:
        """Flat dict suitable for JSONL / CSV rows."""
        return {
            "test_id": self.test_id,
            "scenario": self.scenario,
            "backend": self.backend,
            "question": self.question,
            "predicted_answer": self.predicted_answer,
            "expected_answer": self.expected_answer,
            "passed": self.passed,
            "score": self.score,
            "match_type": self.match_type,
            "retrieval_latency_seconds": round(self.retrieval_latency_seconds, 4),
            "model_latency_seconds": round(self.model_latency_seconds, 4),
            "total_latency_seconds": round(self.total_latency_seconds, 4),
            "retrieved_context_chars": self.retrieved_context_chars,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "estimated_total_tokens": self.estimated_total_tokens,
            "number_of_retrieved_contexts": self.number_of_retrieved_contexts,
            "graphon_group_id": self.graphon_group_id,
            "answer_mode": self.answer_mode,
            "error": self.error,
        }
