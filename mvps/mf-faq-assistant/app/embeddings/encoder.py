"""Query and chunk embeddings, in three modes, of which `local` is the default.

`local` runs `bge-m3` in this process and is what the app ships with: the model
loads in ~7s and answers in ~60ms, so retrieval never depends on the internet when
the corpus does not. `hosted` points the same model id at an OpenAI-compatible
`/v1/embeddings` endpoint, for anyone who wants a container without torch in it.
`off` disables dense retrieval and leaves BM25 alone. All three answer questions.

The hosted path uses the **OpenAI SDK**, which is already present through
`agent-framework`, rather than hand-rolling requests over `httpx`. One HTTP client in
the process, one place where retries and timeouts are configured, and no second
opinion about what an embeddings response looks like.

Because it is the *same model id* on both sides, ingest-time and query-time vectors
stay comparable: the two modes are one retrieval system, not two.

The model handle is a **process-level singleton behind a lock**, not
`st.cache_resource`. Streamlit re-executes its script on every interaction, so a
plain constructor call would reload gigabytes per click -- but `app/` must not import
Streamlit, so the singleton lives here, where the dependency direction allows it.
This is the same reasoning that puts the event loop in `services/async_bridge.py`.

Measured on the target machine (M3, arm64 CPU, no GPU): `bge-m3` takes ~7s to load
and ~986MB resident, a cold query embed takes ~2.0s and a warm one ~0.06s. That
30x gap between first and subsequent calls is why :mod:`app.embeddings.warmup`
exists and why nothing here loads lazily on the first user question.
"""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from app.core.config import Settings, get_settings
from app.core.exceptions import ModelUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)


class Encoder(Protocol):
    """What retrieval needs from an embedding backend."""

    model_id: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row per input text."""
        ...


class LocalEncoder:
    """`bge-m3` via sentence-transformers, on CPU."""

    def __init__(self, model_id: str) -> None:
        """Load the model. Slow by design -- callers do this at startup, not per query."""
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self._model = SentenceTransformer(model_id, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed `texts`, normalised so a dot product is a cosine."""
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class HostedEncoder:
    """The same model, served over an OpenAI-compatible `/v1/embeddings` endpoint."""

    def __init__(self, model_id: str, base_url: str, api_key: str | None, timeout: int) -> None:
        """Build the SDK client. No request is made until the first call."""
        from openai import OpenAI

        self.model_id = model_id
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed `texts` remotely, normalising the result locally.

        Normalisation is done here rather than trusted from the endpoint: the local
        path normalises, and vectors from the two modes have to be comparable to the
        same stored corpus.
        """
        try:
            response = self._client.embeddings.create(model=self.model_id, input=texts)
        except Exception as exc:  # noqa: BLE001 -- degrade to BM25 rather than fail a turn
            raise ModelUnavailableError(f"embedding endpoint failed: {exc}") from exc

        vectors = np.asarray([item.embedding for item in response.data], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


_encoder: Encoder | None = None
_lock = threading.Lock()


def get_encoder(settings: Settings | None = None) -> Encoder | None:
    """Return the process-wide encoder, building it on first use.

    Returns:
        The encoder, or `None` when `EMBEDDING_MODE=off` or the model could not be
        loaded. `None` is a supported state, not an error: retrieval runs on BM25.
    """
    global _encoder
    settings = settings or get_settings()
    if settings.embedding_mode == "off":
        return None

    with _lock:
        if _encoder is not None:
            return _encoder
        try:
            if settings.embedding_mode == "hosted":
                if not settings.embedding_base_url:
                    raise ModelUnavailableError("EMBEDDING_MODE=hosted needs EMBEDDING_BASE_URL")
                _encoder = HostedEncoder(
                    settings.embedding_model_id,
                    settings.embedding_base_url,
                    settings.embedding_api_key,
                    settings.embed_timeout_seconds,
                )
            else:
                logger.info("Loading %s (this takes a few seconds)", settings.embedding_model_id)
                _encoder = LocalEncoder(settings.embedding_model_id)
        except Exception as exc:  # noqa: BLE001
            logger.error("Dense retrieval unavailable: %s. Falling back to BM25.", exc)
            return None
        return _encoder


def reset_encoder() -> None:
    """Drop the cached encoder. For tests, which must not share a real model."""
    global _encoder
    with _lock:
        _encoder = None
