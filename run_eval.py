"""CLI entrypoint: run the BFCL V4 Memory evaluation against one or more backends.

Examples:
    python run_eval.py --backend graphon
    python run_eval.py --backend baseline
    python run_eval.py --backends graphon,baseline
    python run_eval.py --scenario customer --backend graphon
    python run_eval.py --limit 20 --backend graphon
    python run_eval.py --test-id memory_0-customer-0 --backend graphon
    python run_eval.py --force-reindex --backend graphon
    python run_eval.py --graphon-answer-mode direct --backend graphon
    python run_eval.py --graphon-answer-mode llm_from_context --backend graphon
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from data_loader import (
    SCENARIO_FILES,
    data_root_from_config,
    load_answer_key,
    load_config,
    load_test_cases,
    scenario_corpus_path,
)
from evaluator import Evaluator
from metrics import (
    build_full_summary,
    write_csv,
    write_jsonl,
    write_markdown_report,
    write_summary_json,
)
from model_client import estimate_tokens
from schemas import BackendResult, CaseMetrics, MemoryTestCase

logger = logging.getLogger("bfcl_run")

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_DIR / ".env")
    except ImportError:
        logger.debug("python-dotenv not installed; relying on process environment.")


def _ensure_data(cfg: dict) -> Path:
    data_root = data_root_from_config(cfg)
    query_file = data_root / "BFCL_v4_memory.json"
    if not query_file.exists():
        logger.info("BFCL data missing under %s; fetching...", data_root)
        from download_bfcl_data import ensure_data

        ensure_data(cfg)
    return data_root


def _build_backend(name: str, cfg: dict):
    if name == "graphon":
        from graphon_backend import GraphonMemoryBackend

        return GraphonMemoryBackend(cfg)
    if name == "baseline":
        from baseline_backend import BaselineMemoryBackend

        return BaselineMemoryBackend(cfg)
    raise ValueError(f"Unknown backend '{name}'. Choose graphon or baseline.")


# ---------------------------------------------------------------------------
# Answer production
# ---------------------------------------------------------------------------
def _produce_answer(
    backend_name: str,
    answer_mode: str,
    result: BackendResult,
    model_client,
    question: str,
    model_name: str,
) -> tuple[str, dict, str]:
    """Return (predicted_answer, model_stats, effective_answer_mode).

    model_stats has keys: input_tokens, output_tokens, model_latency, error.
    """
    stats = {
        "input_tokens": 0,
        "output_tokens": 0,
        "model_latency": 0.0,
        "error": None,
    }

    # Baseline has no direct answer -> always LLM. Graphon may fall back to
    # direct when it exposed an answer but no retrievable context.
    effective_mode = answer_mode
    if backend_name == "baseline":
        effective_mode = "llm_from_context"
    elif answer_mode == "llm_from_context" and not result.contexts and result.answer:
        effective_mode = "direct"

    if effective_mode == "direct":
        return (result.answer or "").strip(), stats, "direct"

    if model_client is None:
        # No model available: fall back to Graphon's own answer if present.
        return (result.answer or "").strip(), stats, "direct_no_model"

    resp = model_client.answer(question, result.context_text)
    stats["input_tokens"] = resp.input_tokens
    stats["output_tokens"] = resp.output_tokens
    stats["model_latency"] = resp.latency_seconds
    stats["error"] = resp.error
    return resp.text.strip(), stats, "llm_from_context"


# ---------------------------------------------------------------------------
# Core run for one backend
# ---------------------------------------------------------------------------
def _run_backend(
    backend_name: str,
    cfg: dict,
    cases: list[MemoryTestCase],
    answer_key: dict[str, dict],
    data_root: Path,
    *,
    answer_mode: str,
    force_reindex: bool,
    retrieval_k: int,
    model_client,
    evaluator: Evaluator,
    model_name: str,
) -> list[CaseMetrics]:
    backend = _build_backend(backend_name, cfg)
    scenarios = sorted({c.scenario for c in cases if c.scenario in SCENARIO_FILES})
    failed_scenarios: dict[str, str] = {}

    logger.info("[%s] Setting up %d scenario(s): %s", backend_name, len(scenarios), scenarios)
    for scenario in scenarios:
        try:
            backend.setup_scenario(
                scenario, scenario_corpus_path(data_root, scenario), force_reindex
            )
        except Exception as exc:  # noqa: BLE001 - one bad scenario shouldn't kill the run
            logger.error("[%s] Scenario '%s' setup failed: %s", backend_name, scenario, exc)
            failed_scenarios[scenario] = str(exc)

    results: list[CaseMetrics] = []
    for idx, case in enumerate(cases, 1):
        group_id = getattr(backend, "group_id_for", lambda _s: None)(case.scenario)
        if case.scenario in failed_scenarios:
            results.append(
                _error_case(
                    backend_name, case, answer_key, group_id,
                    f"scenario setup failed: {failed_scenarios[case.scenario]}",
                )
            )
            continue

        try:
            result = backend.retrieve_or_answer(case.scenario, case.question, retrieval_k)
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] %s retrieval crashed: %s", backend_name, case.id, exc)
            results.append(_error_case(backend_name, case, answer_key, group_id, str(exc)))
            continue

        if result.error:
            results.append(
                _error_case(backend_name, case, answer_key, result.group_id or group_id, result.error)
            )
            continue

        predicted, mstats, eff_mode = _produce_answer(
            backend_name, answer_mode, result, model_client, case.question, model_name
        )

        entry = answer_key.get(case.id, {"ground_truth": []})
        ev = evaluator.evaluate(case.id, case.scenario, predicted, entry)

        in_tok = mstats["input_tokens"]
        out_tok = mstats["output_tokens"]
        model_latency = mstats["model_latency"]
        total_latency = result.latency_seconds + model_latency

        cm = CaseMetrics(
            test_id=case.id,
            scenario=case.scenario,
            backend=backend_name,
            question=case.question,
            predicted_answer=predicted,
            expected_answer=entry.get("ground_truth", []),
            passed=ev.passed,
            score=ev.score,
            match_type=ev.match_type if not mstats["error"] else "model_error",
            retrieval_latency_seconds=result.latency_seconds,
            model_latency_seconds=model_latency,
            total_latency_seconds=total_latency,
            retrieved_context_chars=result.context_chars,
            estimated_input_tokens=in_tok,
            estimated_output_tokens=out_tok,
            estimated_total_tokens=in_tok + out_tok,
            number_of_retrieved_contexts=result.num_contexts,
            graphon_group_id=result.group_id or group_id,
            answer_mode=eff_mode,
            error=mstats["error"],
        )
        results.append(cm)

        status = "PASS" if ev.passed else "fail"
        logger.info(
            "[%s] (%d/%d) %s [%s] -> %r (%s)",
            backend_name, idx, len(cases), case.id, status,
            predicted[:60], ev.match_type,
        )

    try:
        backend.teardown()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[%s] teardown error: %s", backend_name, exc)

    return results


def _error_case(
    backend_name: str,
    case: MemoryTestCase,
    answer_key: dict[str, dict],
    group_id: str | None,
    error: str,
) -> CaseMetrics:
    entry = answer_key.get(case.id, {"ground_truth": []})
    return CaseMetrics(
        test_id=case.id,
        scenario=case.scenario,
        backend=backend_name,
        question=case.question,
        predicted_answer="",
        expected_answer=entry.get("ground_truth", []),
        passed=False,
        score=0.0,
        match_type="error",
        graphon_group_id=group_id,
        error=error,
    )


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def _filter_cases(
    cases: list[MemoryTestCase],
    *,
    scenario: str | None,
    test_id: str | None,
    limit: int | None,
) -> list[MemoryTestCase]:
    out = cases
    if test_id:
        out = [c for c in out if c.id == test_id]
    if scenario:
        out = [c for c in out if c.scenario == scenario]
    if limit is not None:
        out = out[:limit]
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Graphon on BFCL V4 Memory.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--backend", default=None, help="graphon or baseline")
    parser.add_argument("--backends", default=None, help="comma-separated, e.g. graphon,baseline")
    parser.add_argument("--scenario", default=None, help="restrict to one scenario")
    parser.add_argument("--test-id", default=None, help="run a single test id")
    parser.add_argument("--limit", type=int, default=None, help="cap number of cases")
    parser.add_argument("--k", type=int, default=None, help="retrieval top-k")
    parser.add_argument("--force-reindex", action="store_true", help="rebuild Graphon groups")
    parser.add_argument(
        "--graphon-answer-mode",
        choices=["direct", "llm_from_context"],
        default=None,
        help="how to turn a Graphon response into the candidate answer",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["standard", "ultra"],
        default=None,
        help="Graphon query reasoning effort (overrides config)",
    )
    parser.add_argument(
        "--ingest-format",
        choices=["md", "pdf"],
        default=None,
        help="how the JSON corpus is rendered before Graphon ingestion (overrides config)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    _load_env()
    cfg = load_config(args.config)

    # Resolve backends.
    if args.backends:
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    elif args.backend:
        backends = [args.backend.strip()]
    else:
        backends = ["graphon"]

    answer_mode = args.graphon_answer_mode or cfg.get("graphon_answer_mode", "llm_from_context")
    if args.reasoning_effort:
        cfg.setdefault("graphon", {})["reasoning_effort"] = args.reasoning_effort
    reasoning_effort = cfg.get("graphon", {}).get("reasoning_effort", "standard")
    if args.ingest_format:
        cfg.setdefault("graphon", {})["ingest_format"] = args.ingest_format
    ingest_format = cfg.get("graphon", {}).get("ingest_format", "md")
    retrieval_k = args.k or int(cfg.get("graphon", {}).get("retrieval_k", 8))
    match_mode = cfg.get("evaluation", {}).get("match_mode", "relaxed")
    model_name = cfg.get("model", {}).get("name", "gpt-4o-mini")

    # Data.
    try:
        data_root = _ensure_data(cfg)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not prepare BFCL data: %s", exc)
        return 1

    cases = load_test_cases(data_root / "BFCL_v4_memory.json")
    answer_key = load_answer_key(data_root / "possible_answer" / "BFCL_v4_memory.json")
    cases = _filter_cases(
        cases, scenario=args.scenario, test_id=args.test_id, limit=args.limit
    )
    if not cases:
        logger.error("No test cases match the given filters.")
        return 1
    logger.info("Evaluating %d case(s) across backends: %s", len(cases), backends)

    # Model client (only if any backend/mode needs generation).
    needs_model = ("baseline" in backends) or (
        "graphon" in backends and answer_mode == "llm_from_context"
    )
    model_client = None
    if needs_model:
        try:
            from model_client import build_model_client

            model_client = build_model_client(cfg)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to build model client: %s", exc)
            logger.error("Set OPENAI_API_KEY, or use --graphon-answer-mode direct.")
            return 1

    evaluator = Evaluator(match_mode=match_mode)

    all_metrics: list[CaseMetrics] = []
    run_start = time.time()
    for backend_name in backends:
        try:
            all_metrics.extend(
                _run_backend(
                    backend_name, cfg, cases, answer_key, data_root,
                    answer_mode=answer_mode,
                    force_reindex=args.force_reindex,
                    retrieval_k=retrieval_k,
                    model_client=model_client,
                    evaluator=evaluator,
                    model_name=model_name,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Backend '%s' failed catastrophically: %s", backend_name, exc)

    if not all_metrics:
        logger.error("No results produced.")
        return 1

    # Write artifacts.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    meta = {
        "timestamp_utc": ts,
        "backends": ",".join(backends),
        "num_cases": len(cases),
        "graphon_answer_mode": answer_mode,
        "reasoning_effort": reasoning_effort,
        "ingest_format": ingest_format,
        "match_mode": match_mode,
        "model": model_name if needs_model else "(none)",
        "retrieval_k": retrieval_k,
        "wall_seconds": round(time.time() - run_start, 2),
    }
    summary = build_full_summary(all_metrics, cfg.get("cost", {}), meta)

    write_jsonl(RESULTS_DIR / f"run_{ts}.jsonl", all_metrics)
    write_csv(RESULTS_DIR / f"summary_{ts}.csv", all_metrics)
    write_summary_json(RESULTS_DIR / f"summary_{ts}.json", summary)
    write_markdown_report(RESULTS_DIR / f"report_{ts}.md", summary)

    _print_console_summary(summary)
    return 0


def _print_console_summary(summary: dict) -> None:
    print("\n" + "=" * 60)
    print("BFCL V4 Memory — Graphon Evaluation Summary")
    print("=" * 60)
    for backend, s in summary.get("by_backend", {}).items():
        cost = s["estimated_model_cost"]
        cost_str = f"${cost:.4f}" if cost is not None else "n/a"
        print(
            f"[{backend}] cases={s['total_cases']} passed={s['passed_cases']} "
            f"acc={s['accuracy']:.3f} avg_lat={s['average_latency_seconds']:.2f}s "
            f"p95={s['p95_latency_seconds']:.2f}s tokens={s['total_estimated_tokens']} "
            f"cost={cost_str}"
        )
    print("=" * 60 + "\n")


if __name__ == "__main__":
    sys.exit(main())
