"""Metric collection, aggregation, and result writers.

Produces four artifacts per run: a per-case JSONL log, a CSV of the same rows,
a JSON summary (aggregated by backend / scenario / overall), and a human
readable Markdown report.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from schemas import CaseMetrics

logger = logging.getLogger("bfcl_metrics")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_summary(cases: list[CaseMetrics], cost_cfg: dict | None) -> dict[str, Any]:
    """Aggregate a list of case metrics into summary statistics."""
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    errors = sum(1 for c in cases if c.error)
    latencies = [c.total_latency_seconds for c in cases]
    in_toks = [c.estimated_input_tokens for c in cases]
    out_toks = [c.estimated_output_tokens for c in cases]
    tot_toks = [c.estimated_total_tokens for c in cases]
    total_tokens = sum(tot_toks)
    total_in = sum(in_toks)
    total_out = sum(out_toks)

    cost_cfg = cost_cfg or {}
    in_rate = cost_cfg.get("model_input_per_1m")
    out_rate = cost_cfg.get("model_output_per_1m")
    estimated_cost: float | None = None
    score_per_dollar: float | None = None
    if in_rate is not None and out_rate is not None:
        estimated_cost = (total_in / 1_000_000) * float(in_rate) + (
            total_out / 1_000_000
        ) * float(out_rate)
        if estimated_cost > 0:
            score_per_dollar = passed / estimated_cost

    return {
        "total_cases": total,
        "passed_cases": passed,
        "error_cases": errors,
        "accuracy": (passed / total) if total else 0.0,
        "average_score": _mean([c.score for c in cases]),
        "average_latency_seconds": _mean(latencies),
        "p50_latency_seconds": _percentile(latencies, 50),
        "p95_latency_seconds": _percentile(latencies, 95),
        "average_input_tokens": _mean([float(t) for t in in_toks]),
        "average_output_tokens": _mean([float(t) for t in out_toks]),
        "average_total_tokens": _mean([float(t) for t in tot_toks]),
        "total_estimated_tokens": total_tokens,
        "estimated_model_cost": estimated_cost,
        "score_per_dollar": score_per_dollar,
    }


def build_full_summary(
    cases: list[CaseMetrics], cost_cfg: dict | None, meta: dict | None = None
) -> dict[str, Any]:
    """Build the full summary object aggregated by backend, scenario, overall."""
    by_backend: dict[str, list[CaseMetrics]] = defaultdict(list)
    by_backend_scenario: dict[str, dict[str, list[CaseMetrics]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for c in cases:
        by_backend[c.backend].append(c)
        by_backend_scenario[c.backend][c.scenario].append(c)

    summary: dict[str, Any] = {
        "meta": meta or {},
        "overall": compute_summary(cases, cost_cfg),
        "by_backend": {
            backend: compute_summary(items, cost_cfg)
            for backend, items in by_backend.items()
        },
        "by_scenario": {
            backend: {
                scenario: compute_summary(items, cost_cfg)
                for scenario, items in scen_map.items()
            }
            for backend, scen_map in by_backend_scenario.items()
        },
    }
    return summary


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_jsonl(path: Path, cases: Iterable[CaseMetrics]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c.to_row(), ensure_ascii=False) + "\n")
    logger.info("Wrote per-case JSONL: %s", path)


def write_csv(path: Path, cases: list[CaseMetrics]) -> None:
    if not cases:
        path.write_text("", encoding="utf-8")
        return
    fields = list(cases[0].to_row().keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in cases:
            writer.writerow(c.to_row())
    logger.info("Wrote per-case CSV: %s", path)


def write_summary_json(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote summary JSON: %s", path)


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _summary_table(rows: dict[str, dict]) -> list[str]:
    lines = [
        "| key | cases | passed | accuracy | avg_lat(s) | p95_lat(s) | avg_tok | est_cost($) | score/$ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, s in rows.items():
        lines.append(
            f"| {key} | {s['total_cases']} | {s['passed_cases']} | "
            f"{_fmt(s['accuracy'])} | {_fmt(s['average_latency_seconds'], 3)} | "
            f"{_fmt(s['p95_latency_seconds'], 3)} | {_fmt(s['average_total_tokens'], 1)} | "
            f"{_fmt(s['estimated_model_cost'], 4)} | {_fmt(s['score_per_dollar'], 2)} |"
        )
    return lines


def write_markdown_report(path: Path, summary: dict) -> None:
    meta = summary.get("meta", {})
    lines: list[str] = []
    lines.append("# BFCL V4 Memory — Graphon Evaluation Report")
    lines.append("")
    lines.append(
        "_This evaluates Graphon as a memory/retrieval backend over BFCL V4 Memory "
        "prerequisite conversations. It does not evaluate Graphon as a standalone LLM "
        "or as a general BFCL function-calling model._"
    )
    lines.append("")
    if meta:
        lines.append("## Run metadata")
        lines.append("")
        for k, v in meta.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    lines.append("## Overall")
    lines.append("")
    lines.extend(_summary_table({"overall": summary["overall"]}))
    lines.append("")

    lines.append("## By backend")
    lines.append("")
    lines.extend(_summary_table(summary.get("by_backend", {})))
    lines.append("")

    lines.append("## By scenario")
    lines.append("")
    for backend, scen_map in summary.get("by_scenario", {}).items():
        lines.append(f"### {backend}")
        lines.append("")
        lines.extend(_summary_table(scen_map))
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote Markdown report: %s", path)
