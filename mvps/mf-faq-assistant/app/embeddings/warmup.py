"""Load the models and exercise them once, before the UI accepts a question.

Measured on the target machine: a cold `bge-m3` query embed takes ~2.0s and a warm
one ~0.06s -- a 30x gap, on top of ~7s to load the weights. Paid inside the first
user question, that is the entire latency budget, on every run, for the question a
reviewer is most likely to judge the app by.

So nothing loads lazily. The UI shows a "warming up" state until this returns, which
is honest about what is happening and pays the cost once.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.embeddings.encoder import get_encoder
from app.embeddings.reranker import get_reranker

logger = get_logger(__name__)

#: A question shaped like the real ones, so the warm-up exercises the same code path
#: a user will: tokenisation, the encoder, and a single cross-encoder pair.
_WARMUP_QUERY = "What is the exit load on HDFC Flexi Cap Fund?"
_WARMUP_PASSAGE = (
    "In respect of each purchase / switch-in of Units, an Exit Load of 1.00% is payable "
    "if Units are redeemed / switched-out within 1 year from the date of allotment."
)


@dataclass(slots=True)
class WarmupResult:
    """What was loaded, and what it cost."""

    encoder_ready: bool
    reranker_ready: bool
    seconds: float
    encoder_model: str | None = None
    reranker_model: str | None = None

    @property
    def summary(self) -> str:
        """One line for the sidebar, naming what is actually running."""
        parts = [f"embeddings: {self.encoder_model or 'off (BM25 only)'}"]
        parts.append(f"reranker: {self.reranker_model or 'off'}")
        return " · ".join(parts)


def warm_up(settings: Settings | None = None) -> WarmupResult:
    """Load both models and run one inference through each.

    Never raises: a model that fails to load leaves its component absent, which
    retrieval already handles. A startup that degrades is better than one that stops.
    """
    settings = settings or get_settings()
    started = time.perf_counter()

    encoder = get_encoder(settings)
    if encoder is not None:
        try:
            encoder.encode([_WARMUP_QUERY])
        except Exception as exc:  # noqa: BLE001
            logger.error("Encoder warm-up failed: %s", exc)
            encoder = None

    reranker = get_reranker(settings)
    if reranker is not None:
        try:
            reranker.score(_WARMUP_QUERY, [_WARMUP_PASSAGE])
        except Exception as exc:  # noqa: BLE001
            logger.error("Reranker warm-up failed: %s", exc)
            reranker = None

    result = WarmupResult(
        encoder_ready=encoder is not None,
        reranker_ready=reranker is not None,
        seconds=round(time.perf_counter() - started, 2),
        encoder_model=getattr(encoder, "model_id", None),
        reranker_model=getattr(reranker, "model_id", None),
    )
    logger.info("Warm-up finished in %.2fs -- %s", result.seconds, result.summary)
    return result
