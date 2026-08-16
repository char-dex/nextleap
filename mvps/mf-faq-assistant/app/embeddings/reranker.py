"""Cross-encoder reranking, and why it earns its weight on a four-scheme corpus.

A bi-encoder compares two independently-made summaries of meaning, which is exactly
why near-duplicates collapse together: a chunk about one scheme's exit load and
another scheme's exit load differ by one proper noun, and their vectors barely differ
at all. A cross-encoder reads the question and the passage *jointly*, so the one
token that differs can move the score.

It also produces a score that is comparable **across** queries, which BM25 and
reciprocal-rank fusion cannot: rank 1 of a list of rubbish still ranks 1. That makes
the reranker score the natural abstain threshold, and it is the main reason this
stage exists rather than being a quality nicety.

Measured on the target machine (M3, arm64 CPU): `bge-reranker-base` adds ~1.1GB
resident on top of `bge-m3`, and scores 12 pairs in ~0.32s warm (~0.86s cold). The
larger `bge-reranker-v2-m3` is a config change away for anyone who raises the Docker
VM's memory.
"""

from __future__ import annotations

import threading
from typing import Protocol

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Reranker(Protocol):
    """What retrieval needs from a reranking backend."""

    model_id: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage, higher being more relevant."""
        ...


class LocalReranker:
    """A sentence-transformers `CrossEncoder`, on CPU."""

    def __init__(self, model_id: str) -> None:
        """Load the cross-encoder. Done at startup, never per query."""
        from sentence_transformers import CrossEncoder

        self.model_id = model_id
        self._model = CrossEncoder(model_id, device="cpu")

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score `(query, passage)` pairs jointly."""
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        return [float(s) for s in self._model.predict(pairs, show_progress_bar=False)]


_reranker: Reranker | None = None
_lock = threading.Lock()


def get_reranker(settings: Settings | None = None) -> Reranker | None:
    """Return the process-wide reranker, or `None` when it is off or unavailable.

    `None` is a supported state: retrieval keeps the fused ranking and falls back to
    the weaker BM25/dense floors. Every component that can be absent has a defined,
    honest degradation.
    """
    global _reranker
    settings = settings or get_settings()
    if settings.rerank_mode == "off":
        return None

    with _lock:
        if _reranker is not None:
            return _reranker
        try:
            logger.info("Loading reranker %s", settings.rerank_model_id)
            _reranker = LocalReranker(settings.rerank_model_id)
        except Exception as exc:  # noqa: BLE001
            logger.error("Reranking unavailable: %s. Using fused ranking only.", exc)
            return None
        return _reranker


def reset_reranker() -> None:
    """Drop the cached reranker. For tests."""
    global _reranker
    with _lock:
        _reranker = None
