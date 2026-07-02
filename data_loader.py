"""Load and normalize BFCL V4 Memory data.

Handles both JSON-array and line-delimited (JSONL) serializations robustly, and
turns the per-scenario prerequisite conversations into plain-text/markdown
documents suitable for ingestion into Graphon (which indexes documents, not raw
JSON).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from schemas import MemoryTestCase

logger = logging.getLogger("bfcl_data")

# scenario -> prerequisite conversation filename (under memory_prereq_conversation/)
SCENARIO_FILES: dict[str, str] = {
    "customer": "memory_customer.json",
    "finance": "memory_finance.json",
    "healthcare": "memory_healthcare.json",
    "notetaker": "memory_notetaker.json",
    "student": "memory_student.json",
}

DATA_ROOT_SUFFIX = "bfcl_eval/data"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str | Path = "config.yaml") -> dict:
    """Load config.yaml into a dict, filling in defaults for missing sections."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("data", {})
    cfg.setdefault("graphon", {})
    cfg.setdefault("model", {})
    cfg.setdefault("evaluation", {})
    cfg.setdefault("cost", {})
    return cfg


def data_root_from_config(cfg: dict) -> Path:
    """Return the ``bfcl_eval/data`` directory implied by config."""
    data_dir = Path(cfg["data"].get("data_dir", "./data")).expanduser()
    return (data_dir / DATA_ROOT_SUFFIX).resolve()


# ---------------------------------------------------------------------------
# Robust JSON / JSONL parsing
# ---------------------------------------------------------------------------
def load_records(path: str | Path) -> list[dict]:
    """Parse a file as a list of records, tolerating JSON or JSONL.

    Strategy: try line-delimited JSON first (the BFCL default); if any non-empty
    line fails to parse, fall back to whole-file JSON (array or single object).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []

    # Attempt JSONL: every non-empty, non-comment line is its own object.
    lines = [ln for ln in text.splitlines() if ln.strip()]
    jsonl_ok = True
    records: list[dict] = []
    for ln in lines:
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            jsonl_ok = False
            break
        records.append(obj)
    if jsonl_ok and len(records) >= 1:
        # Guard against a single-line JSON array being mistaken for one record.
        if len(records) == 1 and isinstance(records[0], list):
            return [r for r in records[0] if isinstance(r, dict)]
        return [r for r in records if isinstance(r, dict)]

    # Fall back to whole-file JSON.
    obj = json.loads(stripped)
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        # Some dumps wrap rows under a key; otherwise treat the dict as one record.
        for key in ("data", "records", "rows", "cases"):
            if isinstance(obj.get(key), list):
                return [r for r in obj[key] if isinstance(r, dict)]
        return [obj]
    raise ValueError(f"Unrecognized JSON structure in {p}")


# ---------------------------------------------------------------------------
# Question extraction
# ---------------------------------------------------------------------------
def extract_question_text(question: Any) -> str:
    """Pull the user-facing question text out of BFCL's nested chat structure.

    BFCL stores ``question`` as a list of turns, each turn a list of message
    dicts ``{"role": ..., "content": ...}``. We collect the ``user`` messages
    (falling back to any message content) and join them.
    """
    if isinstance(question, str):
        return question.strip()

    user_msgs: list[str] = []
    any_msgs: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            content = node.get("content")
            role = node.get("role")
            if isinstance(content, str):
                any_msgs.append(content)
                if role == "user":
                    user_msgs.append(content)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(question)
    chosen = user_msgs or any_msgs
    return "\n".join(m.strip() for m in chosen if m.strip()).strip()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
def load_test_cases(path: str | Path) -> list[MemoryTestCase]:
    """Load and normalize BFCL_v4_memory.json into MemoryTestCase objects."""
    records = load_records(path)
    cases: list[MemoryTestCase] = []
    for rec in records:
        tid = rec.get("id")
        if not tid:
            logger.warning("Skipping test record with no id: %r", rec)
            continue
        scenario = rec.get("scenario") or _scenario_from_id(tid)
        cases.append(
            MemoryTestCase(
                id=tid,
                scenario=scenario,
                question=extract_question_text(rec.get("question")),
                raw_question=rec.get("question"),
                involved_classes=list(rec.get("involved_classes", []) or []),
                raw=rec,
            )
        )
    logger.info("Loaded %d BFCL memory test cases from %s", len(cases), path)
    return cases


def _scenario_from_id(test_id: str) -> str:
    """Derive scenario from an id like ``memory_3-customer-3`` -> ``customer``."""
    parts = test_id.split("-")
    if len(parts) >= 2:
        return parts[1]
    return "unknown"


# ---------------------------------------------------------------------------
# Answer key
# ---------------------------------------------------------------------------
def load_answer_key(path: str | Path) -> dict[str, dict]:
    """Load possible_answer/BFCL_v4_memory.json keyed by test id.

    Each value contains ``ground_truth`` (list of acceptable answers), and any
    other fields present (e.g. ``source``). This is scoring-only data; the rest
    of the harness must never expose it to a backend or the model.
    """
    records = load_records(path)
    key: dict[str, dict] = {}
    for rec in records:
        tid = rec.get("id")
        if not tid:
            continue
        gt = rec.get("ground_truth", rec.get("answer"))
        if gt is None:
            gt = []
        if not isinstance(gt, list):
            gt = [gt]
        key[tid] = {"ground_truth": gt, **{k: v for k, v in rec.items() if k != "id"}}
    logger.info("Loaded answer key for %d test cases from %s", len(key), path)
    return key


# ---------------------------------------------------------------------------
# Scenario corpora (the ONLY thing ingested into Graphon)
# ---------------------------------------------------------------------------
def scenario_corpus_path(data_root: Path, scenario: str) -> Path:
    fname = SCENARIO_FILES.get(scenario)
    if not fname:
        raise KeyError(f"Unknown scenario '{scenario}'. Known: {sorted(SCENARIO_FILES)}")
    return data_root / "memory_prereq_conversation" / fname


def load_scenario_corpus(data_root: Path, scenario: str) -> list[dict]:
    """Load the prerequisite conversations for one scenario."""
    path = scenario_corpus_path(data_root, scenario)
    convs = load_records(path)
    logger.info("Loaded %d prereq conversations for scenario '%s'", len(convs), scenario)
    return convs


def render_conversation(conv: dict) -> str:
    """Render one prereq conversation to readable text."""
    lines: list[str] = []
    topic = conv.get("topic")
    cid = conv.get("id", "")
    header = f"## Conversation: {topic}" if topic else "## Conversation"
    if cid:
        header += f" ({cid})"
    lines.append(header)

    question = conv.get("question", [])
    # question is a list of turns; each turn a list of message dicts.
    turn_idx = 0
    if isinstance(question, list):
        for turn in question:
            msgs = turn if isinstance(turn, list) else [turn]
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "user")).capitalize()
                content = str(msg.get("content", "")).strip()
                if content:
                    lines.append(f"{role}: {content}")
            turn_idx += 1
    return "\n".join(lines).strip()


def build_scenario_document(scenario: str, conversations: list[dict]) -> str:
    """Concatenate a scenario's conversations into one markdown document."""
    parts = [
        f"# Memory corpus for scenario: {scenario}",
        "",
        "Prerequisite conversation history. Each section is one prior "
        "conversation the assistant should remember.",
        "",
    ]
    for conv in conversations:
        parts.append(render_conversation(conv))
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def write_scenario_document(
    scenario: str, conversations: list[dict], out_dir: Path
) -> Path:
    """Write the ingestible markdown document for a scenario and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = build_scenario_document(scenario, conversations)
    out_path = out_dir / f"memory_{scenario}.md"
    out_path.write_text(doc, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# PDF rendering (alternative ingestion format)
# ---------------------------------------------------------------------------
_PDF_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u2022": "*",
    "\u00a0": " ", "\u2010": "-", "\u2011": "-", "\u00ad": "",
}


def _pdf_sanitize(text: str) -> str:
    """Normalize unicode punctuation and XML-escape for reportlab Paragraphs."""
    for bad, good in _PDF_REPLACEMENTS.items():
        text = text.replace(bad, good)
    # Drop anything reportlab's default Latin-1 fonts can't render.
    text = text.encode("latin-1", "ignore").decode("latin-1")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_scenario_pdf(
    scenario: str, conversations: list[dict], out_dir: Path
) -> Path:
    """Render a scenario's conversations to a PDF and return its path.

    Same content as the markdown document (topic headings + role-tagged turns),
    laid out as flowable paragraphs so Graphon's document pipeline can extract
    clean text and page structure.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PDF ingestion needs reportlab. Install with: pip install reportlab"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"memory_{scenario}.pdf"

    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    h1, h2 = styles["Heading1"], styles["Heading2"]

    flow = [
        Paragraph(_pdf_sanitize(f"Memory corpus for scenario: {scenario}"), h1),
        Paragraph(
            _pdf_sanitize(
                "Prerequisite conversation history. Each section is one prior "
                "conversation the assistant should remember."
            ),
            body,
        ),
        Spacer(1, 12),
    ]
    for conv in conversations:
        topic = conv.get("topic") or "Conversation"
        cid = conv.get("id", "")
        heading = f"{topic} ({cid})" if cid else topic
        flow.append(Paragraph(_pdf_sanitize(heading), h2))
        question = conv.get("question", [])
        if isinstance(question, list):
            for turn in question:
                msgs = turn if isinstance(turn, list) else [turn]
                for msg in msgs:
                    if not isinstance(msg, dict):
                        continue
                    role = str(msg.get("role", "user")).capitalize()
                    content = str(msg.get("content", "")).strip()
                    if content:
                        flow.append(
                            Paragraph(
                                f"<b>{_pdf_sanitize(role)}:</b> {_pdf_sanitize(content)}",
                                body,
                            )
                        )
        flow.append(Spacer(1, 10))

    SimpleDocTemplate(str(out_path), pagesize=letter).build(flow)
    return out_path
