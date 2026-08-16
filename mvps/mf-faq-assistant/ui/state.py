"""Session state, and the one-time startup that everything else waits on.

Streamlit re-executes this script on every interaction, so anything expensive has to
survive reruns. Two different lifetimes are involved and they are kept apart
deliberately:

* **Process-wide** -- the corpus, the models, the retriever. Cached with
  `st.cache_resource` *here*, in `ui/`, because `app/` must not import Streamlit. The
  model handles are also singletons inside `app/embeddings/`, so even a cache miss
  cannot reload gigabytes twice.
* **Per browser session** -- the transcript, the carried scheme, the busy flag. Held
  in `st.session_state` and gone on reload, which is the privacy promise as much as
  a design choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from app.core.config import Settings, get_settings
from app.core.exceptions import CorpusError, PreflightError
from app.corpus.loader import load_corpus
from app.embeddings.encoder import get_encoder
from app.embeddings.reranker import get_reranker
from app.embeddings.warmup import WarmupResult, warm_up
from app.models.schemas import AssistantReply
from app.retrieval.search import Retriever
from app.services.answer_pipeline import Pipeline


@dataclass(slots=True)
class Turn:
    """One exchange, as the transcript remembers it."""

    question: str
    reply: AssistantReply | None = None


@dataclass(slots=True)
class Startup:
    """Everything built once, and whatever went wrong while building it."""

    pipeline: Pipeline | None
    warmup: WarmupResult | None
    corpus_error: str | None = None
    provider_error: str | None = None
    dense_disabled_reason: str | None = None
    settings: Settings = field(default_factory=get_settings)

    @property
    def ready(self) -> bool:
        """Whether questions can be accepted at all."""
        return self.pipeline is not None


@st.cache_resource(show_spinner=False)
def start_up() -> Startup:
    """Load the corpus, warm the models, check the provider. Once per process.

    Nothing is lazy. A cold `bge-m3` query costs ~2.0s against ~0.06s warm, so paying
    it inside the first user question would miss the latency budget on that question
    every single run -- and it is the question a reviewer is most likely to judge the
    app by.

    Failures are reported, not raised: a missing corpus produces a setup screen, and
    a missing API key produces a working app in degraded mode.
    """
    settings = get_settings()

    try:
        corpus = load_corpus(settings.corpus_dir, settings.embedding_model_id)
    except CorpusError as exc:
        return Startup(pipeline=None, warmup=None, corpus_error=str(exc), settings=settings)

    warmup = warm_up(settings)

    provider_error: str | None = None
    try:
        from app.agents.client import preflight

        preflight()
    except PreflightError as exc:
        provider_error = str(exc)
    except Exception as exc:  # noqa: BLE001 -- an unexpected client problem degrades too
        provider_error = str(exc)

    retriever = Retriever(
        corpus=corpus,
        settings=settings,
        encoder=get_encoder(settings),
        reranker=get_reranker(settings),
    )
    pipeline = Pipeline(
        corpus=corpus,
        retriever=retriever,
        settings=settings,
        provider_available=provider_error is None,
    )
    return Startup(
        pipeline=pipeline,
        warmup=warmup,
        provider_error=provider_error,
        dense_disabled_reason=corpus.dense_disabled_reason,
        settings=settings,
    )


def init_session() -> None:
    """Create this browser session's state on first run."""
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("busy", False)
    st.session_state.setdefault("pending", None)


def turns() -> list[Turn]:
    """The transcript for this session."""
    return st.session_state["turns"]


def is_busy() -> bool:
    """Whether a turn is in flight.

    Streamlit re-runs the script on every interaction, so without this a second
    press starts a second pipeline against the same session state.
    """
    return bool(st.session_state["busy"])


def submit(question: str) -> None:
    """Queue a question, unless one is already running."""
    if is_busy() or not question.strip():
        return
    st.session_state["pending"] = question
    st.session_state["busy"] = True


def take_pending() -> str | None:
    """Pop the queued question, if any."""
    pending = st.session_state.get("pending")
    st.session_state["pending"] = None
    return pending


def finish() -> None:
    """Mark the turn complete and accept input again."""
    st.session_state["busy"] = False


def clear(pipeline: Pipeline | None) -> None:
    """Forget the transcript and the carried scheme together.

    Both, always: a cleared transcript that still remembers which scheme the user was
    asking about would answer the next pronoun question from a conversation that, as
    far as the user is concerned, never happened.
    """
    st.session_state["turns"] = []
    st.session_state["busy"] = False
    st.session_state["pending"] = None
    if pipeline is not None:
        pipeline.state.clear()
