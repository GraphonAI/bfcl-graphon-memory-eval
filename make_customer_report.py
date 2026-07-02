"""Generate a customer-facing PDF report from a Graphon BFCL V4 Memory run.

Reads a direct-mode summary JSON (produced by run_eval.py) and renders a
branded PDF with headline metrics, a per-scenario breakdown, and a comparison
against publicly available BFCL V4 Memory state-of-the-art numbers.

Usage:
    python make_customer_report.py                       # auto-pick latest direct-mode summary
    python make_customer_report.py --summary results/summary_XXXX.json
    python make_customer_report.py --out report/Report.pdf
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from datetime import date
from pathlib import Path

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger("bfcl_report")

PROJECT_DIR = Path(__file__).resolve().parent

# Brand palette.
GRAPHON_BLUE = colors.HexColor("#2563eb")
GRAPHON_DARK = colors.HexColor("#1e293b")
SOTA_GRAY = colors.HexColor("#94a3b8")
LIGHT_ROW = colors.HexColor("#f1f5f9")

# Publicly available BFCL V4 Memory state-of-the-art (best model: Claude 3
# Sonnet), by memory backend. Source: Berkeley Function-Calling Leaderboard V4
# Memory blog, https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html
SOTA_MEMORY = [
    ("Public SOTA\nKey-Value", 53.55),
    ("Public SOTA\nVector", 63.87),
    ("Public SOTA\nRecursive Summ.", 67.74),
]

SCENARIO_ORDER = ["customer", "finance", "healthcare", "notetaker", "student"]
SCENARIO_LABELS = {
    "customer": "Customer Support",
    "finance": "Finance",
    "healthcare": "Healthcare",
    "notetaker": "Personal To-Do",
    "student": "Student Advising",
}


def _find_direct_summary() -> Path:
    """Pick the most recent direct-mode summary JSON under results/."""
    candidates: list[tuple[str, Path]] = []
    for p in glob.glob(str(PROJECT_DIR / "results" / "summary_*.json")):
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("meta", {}).get("graphon_answer_mode") == "direct":
            candidates.append((data["meta"].get("timestamp_utc", ""), Path(p)))
    if not candidates:
        raise FileNotFoundError(
            "No direct-mode summary found in results/. "
            "Run: python run_eval.py --backend graphon --graphon-answer-mode direct"
        )
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _pct(x: float) -> float:
    return round(x * 100, 1)


def _bar_chart(
    data_pairs: list[tuple[str, float]],
    bar_colors: list,
    width: float = 460,
    height: float = 230,
    value_max: float = 100,
) -> Drawing:
    """Build a single-series vertical bar chart Drawing."""
    d = Drawing(width, height)
    chart = VerticalBarChart()
    chart.x = 30
    chart.y = 45
    chart.width = width - 60
    chart.height = height - 75
    chart.data = [[v for _, v in data_pairs]]
    chart.barWidth = 10
    chart.groupSpacing = 14
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = value_max
    chart.valueAxis.valueStep = 20
    chart.valueAxis.labelTextFormat = "%d%%"
    chart.categoryAxis.labels.boxAnchor = "n"
    chart.categoryAxis.labels.dy = -6
    chart.categoryAxis.labels.fontSize = 8
    chart.categoryAxis.labels.angle = 0
    chart.categoryAxis.categoryNames = [name for name, _ in data_pairs]
    # Per-bar colors.
    for i, col in enumerate(bar_colors):
        chart.bars[(0, i)].fillColor = col
    d.add(chart)
    # Value labels above each bar.
    n = len(data_pairs)
    plot_w = chart.width
    step = plot_w / n
    for i, (_, v) in enumerate(data_pairs):
        x = chart.x + step * (i + 0.5)
        y = chart.y + (v / value_max) * chart.height + 4
        lbl = String(x, y, f"{v:.1f}%", fontSize=8, textAnchor="middle")
        lbl.fillColor = GRAPHON_DARK
        d.add(lbl)
    return d


def build_report(summary_path: Path, out_path: Path) -> Path:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    meta = summary["meta"]
    overall = summary["overall"]
    by_scen = summary["by_scenario"]["graphon"]

    acc = _pct(overall["accuracy"])
    passed = overall["passed_cases"]
    total = overall["total_cases"]
    avg_lat = overall["average_latency_seconds"]
    p95 = overall["p95_latency_seconds"]

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "GraphonTitle", parent=styles["Title"], fontSize=24, textColor=GRAPHON_DARK,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "GraphonSubtitle", parent=styles["Normal"], fontSize=13, textColor=GRAPHON_BLUE,
        spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "GraphonMeta", parent=styles["Normal"], fontSize=9, textColor=SOTA_GRAY,
    )
    h2 = ParagraphStyle(
        "GraphonH2", parent=styles["Heading2"], fontSize=14, textColor=GRAPHON_DARK,
        spaceBefore=16, spaceAfter=6,
    )
    body = ParagraphStyle(
        "GraphonBody", parent=styles["BodyText"], fontSize=10.5, leading=15,
    )
    footnote = ParagraphStyle(
        "GraphonFootnote", parent=styles["Normal"], fontSize=8, textColor=SOTA_GRAY,
        leading=11,
    )
    caption = ParagraphStyle(
        "GraphonCaption", parent=styles["Normal"], fontSize=9, textColor=SOTA_GRAY,
        alignment=TA_CENTER, spaceBefore=2,
    )

    flow: list = []

    # -- Header ----------------------------------------------------------
    flow.append(Paragraph("Graphon on BFCL V4 Memory", title_style))
    flow.append(Paragraph("Memory Retrieval Evaluation Report", subtitle_style))
    flow.append(
        Paragraph(
            f"Prepared by Graphon AI &nbsp;|&nbsp; {date.today().isoformat()} "
            f"&nbsp;|&nbsp; {total} questions across 5 domains",
            meta_style,
        )
    )
    flow.append(Spacer(1, 14))

    # -- Executive summary ----------------------------------------------
    flow.append(Paragraph("Executive Summary", h2))
    flow.append(
        Paragraph(
            f"Graphon was evaluated as the memory and retrieval backend for the "
            f"Berkeley Function-Calling Leaderboard (BFCL) V4 Memory task. Across "
            f"all {total} questions in the five BFCL memory domains, Graphon answered "
            f"<b>{passed} correctly for an overall accuracy of {acc}%</b>, with a "
            f"median response time of {overall['p50_latency_seconds']:.1f}s "
            f"({avg_lat:.1f}s average, {p95:.1f}s at the 95th percentile). "
            f"Graphon produced these answers directly from its own knowledge graph, "
            f"with no additional large language model in the loop.",
            body,
        )
    )

    # -- Headline metrics table -----------------------------------------
    flow.append(Paragraph("Headline Results", h2))
    metric_rows = [
        ["Metric", "Value"],
        ["Overall accuracy", f"{acc}%  ({passed}/{total})"],
        ["Domains evaluated", "5 (customer, finance, healthcare, to-do, student)"],
        ["Average latency / question", f"{avg_lat:.2f}s"],
        ["p95 latency", f"{p95:.2f}s"],
        ["External LLM cost", "$0.00 (Graphon answers directly)"],
        ["Errors", str(overall["error_cases"])],
    ]
    mt = Table(metric_rows, colWidths=[2.4 * inch, 3.6 * inch])
    mt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GRAPHON_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    flow.append(mt)

    # -- What was evaluated / method ------------------------------------
    flow.append(Paragraph("What We Evaluated", h2))
    flow.append(
        Paragraph(
            "BFCL V4 Memory tests whether an assistant can recall specific facts "
            "from prior multi-turn conversations. Each of the five domains provides "
            "prerequisite conversations (the user's history) followed by targeted "
            "questions about details mentioned earlier. The methodology was:",
            body,
        )
    )
    method_items = [
        "Ingest each domain's prerequisite conversations into a dedicated Graphon group (one memory store per domain).",
        "Route each question to its domain's group and let Graphon retrieve and answer from its knowledge graph.",
        "Score every answer automatically against the official BFCL answer key.",
    ]
    for i, item in enumerate(method_items, 1):
        flow.append(Paragraph(f"{i}. {item}", body))

    # -- Per-scenario results -------------------------------------------
    flow.append(Paragraph("Accuracy by Domain", h2))
    scen_pairs: list[tuple[str, float]] = []
    scen_rows = [["Domain", "Accuracy", "Correct", "Avg latency"]]
    for scen in SCENARIO_ORDER:
        d = by_scen.get(scen)
        if not d:
            continue
        a = _pct(d["accuracy"])
        scen_pairs.append((SCENARIO_LABELS.get(scen, scen), a))
        scen_rows.append(
            [
                SCENARIO_LABELS.get(scen, scen),
                f"{a}%",
                f"{d['passed_cases']}/{d['total_cases']}",
                f"{d['average_latency_seconds']:.2f}s",
            ]
        )
    st = Table(scen_rows, colWidths=[2.2 * inch, 1.2 * inch, 1.2 * inch, 1.4 * inch])
    st.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GRAPHON_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    flow.append(st)
    flow.append(Spacer(1, 12))
    flow.append(_bar_chart(scen_pairs, [GRAPHON_BLUE] * len(scen_pairs)))
    flow.append(Paragraph("Figure 1. Graphon accuracy by BFCL memory domain.", caption))

    # -- SOTA comparison -------------------------------------------------
    flow.append(Paragraph("Comparison with Publicly Available SOTA", h2))
    flow.append(
        Paragraph(
            f"The chart below places Graphon's overall accuracy alongside the best "
            f"publicly reported results on BFCL V4 Memory, broken out by the three "
            f"memory backends used in the official leaderboard.",
            body,
        )
    )
    flow.append(Spacer(1, 8))
    comp_pairs = [("Graphon", acc)] + [(n, v) for n, v in SOTA_MEMORY]
    comp_colors = [GRAPHON_BLUE] + [SOTA_GRAY] * len(SOTA_MEMORY)
    flow.append(_bar_chart(comp_pairs, comp_colors))
    flow.append(
        Paragraph(
            "Figure 2. Graphon vs. best publicly reported BFCL V4 Memory accuracy "
            "(Claude 3 Sonnet, per backend).",
            caption,
        )
    )
    flow.append(Spacer(1, 10))
    flow.append(
        Paragraph(
            "Sources &amp; notes: Public SOTA figures are the highest reported "
            "per-backend accuracies on BFCL V4 Memory (Berkeley Function-Calling "
            "Leaderboard V4 Memory, gorilla.cs.berkeley.edu). The Graphon result "
            "uses Graphon as an external memory backend with full ingestion of the "
            "prerequisite conversations, retrieving and answering directly; the "
            "public figures reflect models self-managing memory via tool calls, so "
            "the setups differ.",
            footnote,
        )
    )

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        title="Graphon on BFCL V4 Memory - Evaluation Report",
        author="Graphon AI",
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
    )
    doc.build(flow)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the customer PDF report.")
    parser.add_argument("--summary", default=None, help="Path to a direct-mode summary JSON")
    parser.add_argument(
        "--out",
        default=str(PROJECT_DIR / "results" / "Graphon_BFCL_V4_Memory_Report.pdf"),
        help="Output PDF path",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    summary_path = Path(args.summary) if args.summary else _find_direct_summary()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Building report from %s", summary_path.name)
    build_report(summary_path, out_path)
    logger.info("Wrote report: %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
