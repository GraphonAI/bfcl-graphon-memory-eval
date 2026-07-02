"""Graphon memory backend.

Wraps the official ``graphon-client`` SDK (https://app.graphon.ai/docs). Each
BFCL memory scenario becomes one Graphon group built from that scenario's
prerequisite conversations (rendered to a markdown document, since Graphon
indexes documents rather than raw JSON). Questions are routed to the matching
group and answered via ``query_group``.

Only the prerequisite conversation corpora are ingested here. The BFCL query
set and answer key are never uploaded.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

from data_loader import load_records, write_scenario_document, write_scenario_pdf
from schemas import BackendResult, RetrievedContext

logger = logging.getLogger("bfcl_graphon")

_CITATION_RE = re.compile(r"\[\[SRC:\d+\]\]")


def strip_citations(text: str) -> str:
    """Remove Graphon inline citation markers like ``[[SRC:0001]]``."""
    return _CITATION_RE.sub("", text or "").replace("  ", " ").strip()


class MemoryBackend(ABC):
    """Common interface for memory/retrieval backends (Graphon, baseline, ...)."""

    name: str

    @abstractmethod
    def setup_scenario(
        self, scenario: str, corpus_path: Path, force_reindex: bool = False
    ) -> None: ...

    @abstractmethod
    def retrieve_or_answer(
        self, scenario: str, question: str, k: int = 8
    ) -> BackendResult: ...

    def teardown(self) -> None:  # optional
        return None


class GraphonMemoryBackend(MemoryBackend):
    name = "graphon"

    def __init__(self, cfg: dict) -> None:
        import os

        gcfg = cfg.get("graphon", {})
        self.api_key = os.environ.get("GRAPHON_API_KEY")
        if not self.api_key:
            raise ValueError("GRAPHON_API_KEY is not set (env or .env).")
        self.base_url = os.environ.get("GRAPHON_BASE_URL") or gcfg.get("base_url")
        self.group_name_prefix = gcfg.get("group_name_prefix", "bfcl-v4-memory")
        self.build_timeout = int(gcfg.get("build_timeout_seconds", 3600))
        self.reasoning_effort = gcfg.get("reasoning_effort", "standard")
        self.default_k = int(gcfg.get("retrieval_k", 8))
        # How the JSON corpus is rendered before upload: "md" or "pdf".
        self.ingest_format = str(gcfg.get("ingest_format", "md")).lower()

        project_dir = Path(__file__).resolve().parent
        self.cache_file = project_dir / gcfg.get(
            "groups_cache_file", ".graphon_groups_cache.json"
        )
        self.docs_dir = project_dir / ".graphon_docs"
        self._groups: dict[str, str] = self._load_cache()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._client = None

    # -- group cache -------------------------------------------------------
    def _load_cache(self) -> dict[str, str]:
        if self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Corrupt group cache at %s; ignoring.", self.cache_file)
        return {}

    def _save_cache(self) -> None:
        self.cache_file.write_text(json.dumps(self._groups, indent=2), encoding="utf-8")

    # -- async plumbing ----------------------------------------------------
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from graphon_client import GraphonClient
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'graphon-client' package is required. "
                "Install with: pip install graphon-client"
            ) from exc

        self._loop = asyncio.new_event_loop()
        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        try:
            client = GraphonClient(**kwargs)
        except TypeError:
            # SDK version may not accept base_url; retry without it.
            client = GraphonClient(api_key=self.api_key)
        self._loop.run_until_complete(client.__aenter__())
        self._client = client
        return client

    def _run(self, coro):
        self._ensure_client()
        assert self._loop is not None
        return self._loop.run_until_complete(coro)

    # -- setup -------------------------------------------------------------
    def setup_scenario(
        self, scenario: str, corpus_path: Path, force_reindex: bool = False
    ) -> None:
        """Ingest a scenario's prereq conversations and build/reuse its group."""
        cached = self._groups.get(scenario)
        if cached and not force_reindex:
            if self._group_is_ready(cached):
                logger.info("Reusing Graphon group for '%s': %s", scenario, cached)
                return
            logger.warning(
                "Cached group %s for '%s' not ready/found; rebuilding.", cached, scenario
            )

        if cached and force_reindex:
            self._delete_group_safe(cached)
            self._groups.pop(scenario, None)
            self._save_cache()

        conversations = load_records(corpus_path)
        if self.ingest_format == "pdf":
            doc_path = write_scenario_pdf(scenario, conversations, self.docs_dir)
        else:
            doc_path = write_scenario_document(scenario, conversations, self.docs_dir)
        logger.info(
            "Ingesting scenario '%s' (%d conversations, format=%s) -> %s",
            scenario,
            len(conversations),
            self.ingest_format,
            doc_path.name,
        )

        client = self._ensure_client()
        group_name = f"{self.group_name_prefix}-{scenario}"
        group_id = self._run(
            client.upload_process_and_create_group(
                group_name=group_name,
                file_paths=[str(doc_path)],
                wait_for_ready=True,
                timeout=self.build_timeout,
            )
        )
        self._groups[scenario] = group_id
        self._save_cache()
        logger.info("Scenario '%s' ready as group %s", scenario, group_id)

    def _group_is_ready(self, group_id: str) -> bool:
        try:
            client = self._ensure_client()
            detail = self._run(client.get_group_status(group_id))
            status = getattr(detail, "status", None)
            return status == "SUCCESS"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not verify group %s: %s", group_id, exc)
            return False

    def _delete_group_safe(self, group_id: str) -> None:
        try:
            client = self._ensure_client()
            self._run(client.delete_group(group_id))
            logger.info("Deleted old group %s", group_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to delete group %s: %s", group_id, exc)

    def group_id_for(self, scenario: str) -> str | None:
        return self._groups.get(scenario)

    # -- query -------------------------------------------------------------
    def retrieve_or_answer(
        self, scenario: str, question: str, k: int = 8
    ) -> BackendResult:
        group_id = self._groups.get(scenario)
        if not group_id:
            return BackendResult(
                error=f"No Graphon group set up for scenario '{scenario}'. "
                "Run setup_scenario first."
            )
        k = k or self.default_k
        t0 = time.time()
        try:
            client = self._ensure_client()
            resp = self._run(
                client.query_group(
                    group_id,
                    question,
                    return_source_data=True,
                    reasoning_effort=self.reasoning_effort,
                )
            )
        except Exception as exc:  # noqa: BLE001 - record and continue
            latency = time.time() - t0
            logger.error("Graphon query failed (%s): %s", scenario, exc)
            return BackendResult(
                latency_seconds=latency, group_id=group_id, error=str(exc)
            )
        latency = time.time() - t0

        raw_answer = getattr(resp, "answer", "") or ""
        sources = getattr(resp, "sources", {}) or {}
        contexts = self._contexts_from_sources(sources, k)
        return BackendResult(
            contexts=contexts,
            answer=strip_citations(raw_answer),
            raw={"answer": raw_answer, "sources": sources},
            latency_seconds=latency,
            group_id=group_id,
        )

    @staticmethod
    def _contexts_from_sources(sources: dict, k: int) -> list[RetrievedContext]:
        """Turn Graphon's ``sources`` map into ranked RetrievedContext objects."""
        items: list[RetrievedContext] = []
        for key, entry in sources.items():
            if not isinstance(entry, dict):
                continue
            score = entry.get("score")
            src = entry.get("source", entry)
            text = ""
            if isinstance(src, dict):
                # documents -> text; audio -> transcript; else stringify metadata.
                text = src.get("text") or src.get("transcript") or ""
                if not text:
                    label = src.get("file_name") or ""
                    text = f"{label}".strip()
            if not text:
                continue
            items.append(
                RetrievedContext(
                    text=text,
                    score=float(score) if isinstance(score, (int, float)) else None,
                    source_ref=str(key),
                    metadata=src if isinstance(src, dict) else {},
                )
            )
        items.sort(key=lambda c: (c.score is not None, c.score or 0.0), reverse=True)
        return items[:k]

    # -- teardown ----------------------------------------------------------
    def teardown(self) -> None:
        if self._client is not None and self._loop is not None:
            try:
                self._loop.run_until_complete(self._client.__aexit__(None, None, None))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing Graphon client: %s", exc)
            finally:
                self._loop.close()
                self._client = None
                self._loop = None
