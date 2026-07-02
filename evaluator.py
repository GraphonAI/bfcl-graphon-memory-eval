"""Score predicted answers against the BFCL possible_answer key.

The answer key gives, per test id, a list of acceptable ``ground_truth`` answers
(e.g. ``["35", "thirty five"]``). We support strict (normalized exact) and
relaxed (normalized whole-word containment) matching, plus a guarded regex path
for entries that are clearly patterns.

The answer key is used ONLY here, after an answer has already been produced.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from schemas import EvalResult

logger = logging.getLogger("bfcl_eval")

_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")
_REGEX_HINT_RE = re.compile(r"(\\d|\\w|\\b|\.\*|\[.+\]|\(\?|\+\)|\{\d)")


def normalize(text: str, *, drop_punct: bool = True) -> str:
    """Lowercase, collapse whitespace, and optionally strip punctuation."""
    if text is None:
        return ""
    s = str(text).strip().lower()
    if drop_punct:
        s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _looks_like_regex(expected: str) -> bool:
    return bool(_REGEX_HINT_RE.search(expected))


def _match_one(predicted: str, expected: Any, *, strict: bool) -> str | None:
    """Return a match_type string if ``predicted`` satisfies ``expected``, else None."""
    # Non-string acceptable answers (numbers, JSON-like): compare stringified.
    if not isinstance(expected, str):
        exp_norm = normalize(json_dumps(expected))
        pred_norm = normalize(predicted)
        if exp_norm and exp_norm == pred_norm:
            return "normalized_exact"
        if not strict and exp_norm and exp_norm in pred_norm:
            return "substring"
        return None

    pred_norm = normalize(predicted)
    exp_norm = normalize(expected)

    if predicted.strip() == expected.strip():
        return "exact"
    if exp_norm and pred_norm == exp_norm:
        return "normalized_exact"
    if strict:
        return None

    # Guarded regex: only if the expected value clearly looks like a pattern.
    if _looks_like_regex(expected):
        try:
            if re.search(expected, predicted, flags=re.IGNORECASE):
                return "regex"
        except re.error:
            pass

    # Relaxed: whole-word containment of the acceptable answer in the prediction.
    if exp_norm and re.search(rf"\b{re.escape(exp_norm)}\b", pred_norm):
        return "substring"
    return None


def json_dumps(obj: Any) -> str:
    import json

    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(obj)


class Evaluator:
    def __init__(self, match_mode: str = "relaxed") -> None:
        self.strict = match_mode == "strict"
        self.match_mode = match_mode

    def evaluate(
        self,
        test_id: str,
        scenario: str,
        predicted_answer: str,
        answer_entry: dict,
    ) -> EvalResult:
        """Score one prediction against its answer-key entry."""
        expected_list = answer_entry.get("ground_truth", [])
        if not isinstance(expected_list, list):
            expected_list = [expected_list]

        predicted = (predicted_answer or "").strip()
        match_type = "none"
        passed = False

        # A model that abstains never counts as correct unless UNKNOWN is expected.
        pred_is_unknown = normalize(predicted) in {"unknown", ""}

        for expected in expected_list:
            mt = _match_one(predicted, expected, strict=self.strict)
            if mt is not None:
                if pred_is_unknown and normalize(str(expected)) != "unknown":
                    continue
                match_type = mt
                passed = True
                break

        return EvalResult(
            test_id=test_id,
            scenario=scenario,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted_answer=predicted,
            expected_answer=expected_list,
            match_type=match_type,
            details={
                "match_mode": self.match_mode,
                "predicted_unknown": pred_is_unknown,
                "source": answer_entry.get("source"),
            },
        )
