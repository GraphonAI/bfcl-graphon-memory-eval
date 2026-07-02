# BFCL V4 Memory → Graphon Evaluation Harness

A focused benchmark harness that evaluates **Graphon as a memory / retrieval
backend** on the **BFCL V4 Memory** task only.

> This evaluates Graphon as a memory/retrieval backend over BFCL V4 Memory
> prerequisite conversations. It does not evaluate Graphon as a standalone LLM
> or as a general BFCL function-calling model.

## Quickstart

```bash
git clone https://github.com/GraphonAI/bfcl-graphon-memory-eval.git
cd bfcl-graphon-memory-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # add GRAPHON_API_KEY (get one at https://app.graphon.ai/)
python download_bfcl_data.py  # fetch the BFCL V4 Memory files

# Recommended configuration: Graphon answers directly from its knowledge graph.
python run_eval.py --backend graphon --graphon-answer-mode direct

# Fast smoke test (5 questions):
python run_eval.py --limit 5 --backend graphon --graphon-answer-mode direct
```

`direct` mode needs only `GRAPHON_API_KEY`. Set `OPENAI_API_KEY` as well only if
you use the `baseline` backend or `--graphon-answer-mode llm_from_context`.
Results are written to `results/` (JSONL, CSV, JSON summary, Markdown report).
Generate a formatted PDF report with `python make_customer_report.py`.

## What this project does

For each BFCL V4 Memory scenario (`customer`, `finance`, `healthcare`,
`notetaker`, `student`):

1. Renders that scenario's **prerequisite conversations** into a document and
   ingests it into Graphon as **one group per scenario**.
2. Routes each memory question to its scenario's group and retrieves relevant
   memory (and, optionally, Graphon's own answer).
3. Uses a **fixed LLM** to answer the question using only the retrieved context
   (or uses Graphon's answer directly, depending on the answer mode).
4. Scores the answer against the BFCL `possible_answer` key and reports
   **accuracy, latency, token usage, retrieval usage, and cost estimates**.

An optional **local TF-IDF baseline** retrieves from the same corpus and answers
with the same fixed LLM, giving a sanity-check floor for Graphon's retrieval.

The benchmark question is: _given BFCL V4 Memory prerequisite conversations, can
Graphon retrieve enough relevant memory for a fixed agent/LLM to answer the
memory questions accurately and efficiently?_

## What this project does NOT do

- It does **not** implement general BFCL (function calling, AST, executable, etc.).
- It does **not** implement PinchBench.
- It does **not** implement any "CompanyA" comparison.
- It is **not** a broad, multi-benchmark framework.
- It does **not** evaluate Graphon as a standalone LLM or a function-calling model.

## Why only BFCL V4 Memory?

BFCL V4 Memory is the slice of BFCL whose task shape — remember prior
conversation content, then answer questions about it — maps directly onto what a
memory/retrieval backend is supposed to provide. It lets us isolate retrieval
quality while holding the answer LLM fixed.

## Which BFCL files are ingested into Graphon

Only the per-scenario prerequisite conversations:

- `bfcl_eval/data/memory_prereq_conversation/memory_customer.json`   → group `customer`
- `bfcl_eval/data/memory_prereq_conversation/memory_finance.json`    → group `finance`
- `bfcl_eval/data/memory_prereq_conversation/memory_healthcare.json` → group `healthcare`
- `bfcl_eval/data/memory_prereq_conversation/memory_notetaker.json`  → group `notetaker`
- `bfcl_eval/data/memory_prereq_conversation/memory_student.json`    → group `student`

(These JSON conversations are rendered to a markdown document per scenario before
upload, because Graphon indexes documents rather than raw JSON.)

## Which BFCL files are NOT ingested

> **Data-leakage warning:** Do not ingest `bfcl_eval/data/BFCL_v4_memory.json` or
> `bfcl_eval/data/possible_answer/BFCL_v4_memory.json` into Graphon. The first is
> the test query set and the second is the answer key. Only the
> `memory_prereq_conversation` scenario files should be ingested.

`BFCL_v4_memory.json` (the questions) is read only to drive queries; the answer
key is read only by the evaluator, after an answer has been produced.

## Layout

```
bfcl-graphon-memory-eval/
  README.md
  requirements.txt
  .env.example
  config.yaml
  run_eval.py              # CLI orchestrator
  download_bfcl_data.py    # fetch/copy the 7 BFCL files
  data_loader.py           # robust JSON/JSONL loaders + scenario doc rendering
  graphon_backend.py       # Graphon SDK integration (groups, query)
  baseline_backend.py      # naive local TF-IDF retrieval baseline
  model_client.py          # fixed OpenAI-compatible answer LLM
  evaluator.py             # scoring against possible_answer
  metrics.py               # aggregation + JSONL/CSV/JSON/Markdown writers
  make_customer_report.py  # render a branded PDF report from a run
  schemas.py             # dataclasses
  results/               # run outputs
```

## Setup

```bash
cd bfcl-graphon-memory-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill in the keys
```

### Configure Graphon

Set `GRAPHON_API_KEY` in `.env` (get it from https://app.graphon.ai/). Optional
overrides live in `config.yaml` under `graphon:` (base URL, group name prefix,
reasoning effort, retrieval `k`, build timeout) or via `GRAPHON_BASE_URL`.
See the Graphon API docs: https://app.graphon.ai/docs

### Configure the model

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`. The same model is used for
both Graphon and the baseline. Point `OPENAI_BASE_URL` at any OpenAI-compatible
endpoint to swap providers. Cost rates (per 1M tokens) are set in `config.yaml`
under `cost:`.

### Download the data

```bash
python download_bfcl_data.py                      # download from GitHub
python download_bfcl_data.py --bfcl-repo-path /path/to/gorilla   # copy from a local checkout
```

(`run_eval.py` also auto-downloads the data on first run if it is missing.)

## How to run the benchmark

```bash
# Graphon over all memory scenarios
python run_eval.py --backend graphon

# Baseline only
python run_eval.py --backend baseline

# Both, side by side
python run_eval.py --backends graphon,baseline
```

### Run one scenario

```bash
python run_eval.py --scenario customer --backend graphon
```

### Run a small smoke test

```bash
python run_eval.py --limit 5 --backend graphon
# or a single case
python run_eval.py --test-id memory_0-customer-0 --backend graphon
```

### Answer modes

```bash
# Use Graphon's own answer as the candidate
python run_eval.py --graphon-answer-mode direct --backend graphon

# Retrieve context from Graphon, answer with the fixed LLM (default)
python run_eval.py --graphon-answer-mode llm_from_context --backend graphon
```

`llm_from_context` is the default when Graphon exposes retrievable context; the
harness automatically falls back to `direct` for a case where Graphon returned an
answer but no retrievable sources. The baseline always uses `llm_from_context`.

### Rebuild Graphon groups

```bash
python run_eval.py --force-reindex --backend graphon
```

Scenario → `group_id` mappings are cached in `.graphon_groups_cache.json` so
reruns reuse existing groups. `--force-reindex` deletes and rebuilds them.

## Output files

Each run writes, under `results/`:

- `run_<timestamp>.jsonl`     — one row per (test case, backend)
- `summary_<timestamp>.csv`   — the same rows in CSV
- `summary_<timestamp>.json`  — aggregated by backend / scenario / overall
- `report_<timestamp>.md`     — human-readable Markdown report

## How to interpret the results

- **accuracy** — fraction of questions whose answer matched an acceptable
  `ground_truth` value (relaxed, normalized whole-word containment by default;
  switch to `strict` in `config.yaml`).
- **latency** — `retrieval_latency` (backend) + `model_latency` (fixed LLM). p50
  and p95 are reported per group.
- **token usage / cost** — measured on the fixed LLM (input/output tokens). Cost
  uses the per-1M rates in `config.yaml`. Graphon-side cost is `null` unless you
  set `cost.graphon_per_query`.
- **retrieval usage** — `number_of_retrieved_contexts` and
  `retrieved_context_chars` show how much memory each answer relied on.
- **score_per_dollar** — passed cases per estimated model dollar, when cost is
  configured.

Compare Graphon vs. baseline at equal answer LLM and prompt: a higher Graphon
accuracy at comparable or lower context size indicates stronger memory
retrieval.

## Notes & caveats

- One group per scenario means all of a scenario's conversations share a single
  memory store. In BFCL V4 Memory each scenario's prerequisite conversations
  belong to one persona/journey, so this is coherent.
- Case counts depend on the BFCL version you download; the harness never
  hardcodes them.
- Graphon calls are isolated in `graphon_backend.py`; adding another memory
  backend means implementing the `MemoryBackend` interface (`setup_scenario`,
  `retrieve_or_answer`, `teardown`).
