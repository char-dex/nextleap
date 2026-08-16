"""The sidebar: what is in scope, where the answers come from, and what is degraded.

Everything here is a claim the app is making about itself, so it is rendered from
real state rather than written as copy: the source count comes from the manifest, the
date from the snapshot, the model names from what actually loaded. A sidebar that
says "reranker: on" while the reranker failed to load is worse than no sidebar.
"""

from __future__ import annotations

import streamlit as st

from app.corpus.aliases import DISPLAY_NAMES
from app.models.schemas import SchemeId
from app.services import templates as T
from ui import state as S


def render(startup: S.Startup) -> None:
    """Draw the sidebar for a started-up app."""
    pipeline = startup.pipeline
    assert pipeline is not None

    with st.sidebar:
        st.subheader("In scope")
        st.markdown("**HDFC Mutual Fund**")
        for scheme in SchemeId:
            st.markdown(f"- {DISPLAY_NAMES[scheme]}")

        st.divider()
        st.subheader("Sources")
        manifest = pipeline.corpus.manifest
        st.markdown(f"{manifest.n_docs} official pages · {manifest.n_chunks} passages")
        st.caption(f"Snapshot built {manifest.built_at.isoformat()}")

        st.divider()
        st.subheader("Retrieval")
        warmup = startup.warmup
        if warmup is not None:
            st.caption(warmup.summary)
        store = pipeline.corpus.store
        st.caption(f"vector store: {store.backend if store else 'none'}")
        st.caption(f"provider: {startup.settings.model_provider} · {startup.settings.model_name}")

        if startup.dense_disabled_reason:
            st.warning(f"Dense retrieval off: {startup.dense_disabled_reason}")
        if startup.provider_error:
            st.warning(
                "No language model configured, so answers are shown as the source "
                "passage plus its citation."
            )
        if not startup.settings.guardrails_enabled:
            st.error("Guardrails are DISABLED. Debugging only — do not demo in this state.")

        st.divider()
        st.button(
            "Clear conversation",
            use_container_width=True,
            disabled=S.is_busy(),
            on_click=S.clear,
            args=(pipeline,),
        )
        st.caption(T.DISCLAIMER)


def render_staleness(startup: S.Startup) -> None:
    """Warn above the chat when the snapshot has aged past its threshold."""
    pipeline = startup.pipeline
    if pipeline is None:
        return
    freshness = pipeline.freshness
    if freshness.is_stale:
        st.warning(T.STALE_BANNER.format(days=freshness.days_old))


def render_setup_error(startup: S.Startup) -> None:
    """The screen shown when the app cannot run at all.

    A missing corpus is a setup problem with a known fix, so the fix is the screen --
    not a stack trace, and not an app that starts and then abstains on everything.
    """
    st.title("Mutual Fund FAQ Assistant")
    st.error(startup.corpus_error or "The app could not start.")
    st.markdown(
        "Build the corpus snapshot first:\n\n"
        "```bash\n"
        "python scripts/ingest.py --embed\n"
        "```\n\n"
        "It fetches the 24 official pages listed in `corpus/sources.yaml`, chunks and "
        "tags them, and writes the snapshot the app reads."
    )
