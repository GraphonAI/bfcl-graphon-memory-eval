"""Fixed answer LLM used identically by every memory backend.

The same client answers questions for both Graphon (in ``llm_from_context``
mode) and the baseline, so any accuracy difference is attributable to retrieval
quality rather than the generator. The client is OpenAI-compatible; point
``OPENAI_BASE_URL`` at any compatible endpoint to swap providers.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger("bfcl_model")

ANSWER_PROMPT = """You are answering a BFCL V4 Memory benchmark question.
Use only the provided memory context.
If the answer is not present in the context, say "UNKNOWN".
Return only the answer, with no extra explanation.

Question:
{question}

Memory context:
{context}"""


@dataclass
class ModelResponse:
    """Result of one LLM answer generation."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    model: str
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@lru_cache(maxsize=8)
def _encoding_for(model: str):
    """Return a tiktoken encoding for a model, or None if tiktoken is absent."""
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:  # noqa: BLE001 - unknown model name
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001
            return None


def estimate_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Best-effort token count. Uses tiktoken if available, else ~4 chars/token."""
    if not text:
        return 0
    enc = _encoding_for(model)
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:  # noqa: BLE001
            pass
    return max(1, len(text) // 4)


class BaseModelClient:
    """Interface for answer generators, to make providers swappable."""

    model: str

    def answer(self, question: str, context: str) -> ModelResponse:  # pragma: no cover
        raise NotImplementedError


class OpenAIModelClient(BaseModelClient):
    """OpenAI-compatible chat client."""

    def __init__(
        self,
        model: str | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'openai' package is required. Install with: pip install openai"
            ) from exc

        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set (env or .env).")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info("Model client ready: model=%s base_url=%s", self.model, base_url or "default")

    def answer(self, question: str, context: str) -> ModelResponse:
        prompt = ANSWER_PROMPT.format(question=question, context=context or "(no context)")
        t0 = time.time()
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            latency = time.time() - t0
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            if usage is not None:
                in_tok = getattr(usage, "prompt_tokens", 0) or 0
                out_tok = getattr(usage, "completion_tokens", 0) or 0
            else:
                in_tok = estimate_tokens(prompt, self.model)
                out_tok = estimate_tokens(text, self.model)
            return ModelResponse(
                text=text,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_seconds=latency,
                model=self.model,
            )
        except Exception as exc:  # noqa: BLE001 - record and continue the run
            latency = time.time() - t0
            logger.error("Model call failed: %s", exc)
            return ModelResponse(
                text="",
                input_tokens=estimate_tokens(prompt, self.model),
                output_tokens=0,
                latency_seconds=latency,
                model=self.model,
                error=str(exc),
            )


def build_model_client(cfg: dict) -> OpenAIModelClient:
    """Construct the answer LLM from config + environment."""
    mcfg = cfg.get("model", {})
    return OpenAIModelClient(
        model=os.environ.get("OPENAI_MODEL") or mcfg.get("name"),
        temperature=float(mcfg.get("temperature", 0.0)),
        max_tokens=int(mcfg.get("max_tokens", 256)),
    )
