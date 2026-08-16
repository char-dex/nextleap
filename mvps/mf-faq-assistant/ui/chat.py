"""The chat surface: welcome, examples, transcript, and the guarded stream.

Two rendering rules that the rest of the app depends on:

* **The citation is painted before the prose.** Call A has already fixed and verified
  it, so the source link and the date can appear the moment generation starts. For a
  facts-only tool that is also the right emphasis: the source first, the wording
  under it.
* **A retraction replaces the bubble.** When a guard fails mid-stream in a way that
  invalidates the turn, the sentences already on screen are swapped for the refusal
  and a line saying a draft was withdrawn. Quietly leaving text the user has already
  read would be exactly what the design forbids.
"""

from __future__ import annotations

import streamlit as st

from app.models.schemas import AssistantReply, Outcome
from app.services import templates as T
from app.services.answer_pipeline import Pipeline
from app.services.async_bridge import iter_sync
from ui import state as S

_ICON = {Outcome.ANSWER: "📄", Outcome.DEGRADED: "📄"}


def render_header() -> None:
    """Title and the permanent disclaimer."""
    st.title("Mutual Fund FAQ Assistant")
    st.caption("HDFC Mutual Fund schemes · sourced from official pages")
    st.info(f"**{T.DISCLAIMER}**", icon="ℹ️")


def render_examples() -> None:
    """Three example questions, as buttons that submit directly."""
    st.write(T.WELCOME)
    columns = st.columns(len(T.EXAMPLE_QUESTIONS))
    for column, question in zip(columns, T.EXAMPLE_QUESTIONS, strict=True):
        with column:
            st.button(
                question,
                key=f"example::{question}",
                use_container_width=True,
                disabled=S.is_busy(),
                on_click=S.submit,
                args=(question,),
            )


def render_transcript() -> None:
    """Replay the session's turns."""
    for turn in S.turns():
        with st.chat_message("user"):
            st.write(turn.question)
        if turn.reply is not None:
            with st.chat_message("assistant"):
                render_reply(turn.reply)


def render_reply(reply: AssistantReply) -> None:
    """Render one finished reply: prefix, text, source, date."""
    if reply.scheme_was_carried and reply.scheme is not None:
        from app.corpus.aliases import DISPLAY_NAMES

        st.caption(f"For {DISPLAY_NAMES[reply.scheme]}:")
    if reply.retracted:
        st.warning(T.RETRACTED_NOTE)
    st.markdown(reply.text)
    if reply.footnote:
        st.caption(reply.footnote)
    _render_source(reply)


def _render_source(reply: AssistantReply) -> None:
    if reply.citation is not None:
        st.markdown(f"**Source:** [{reply.citation.title}]({reply.citation.url})")
    elif reply.educational_url is not None:
        st.markdown(f"**Read more:** {reply.educational_url}")
    if reply.sources_updated_at is not None and reply.citation is not None:
        st.caption(f"Last updated from sources: {reply.sources_updated_at.isoformat()}")


def run_turn(pipeline: Pipeline, question: str) -> None:
    """Run one question, painting validated sentences as they are released."""
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        body = st.empty()
        shown: list[str] = []
        reply: AssistantReply | None = None

        # Events are consumed here, on the script's own thread. The pipeline runs on
        # the shared event loop in a background thread, and Streamlit refuses to draw
        # from a thread with no script context -- painting from a pipeline callback
        # raises NoSessionContext, which is how this was found.
        with st.spinner("Checking the sources…"):
            for kind, payload in iter_sync(lambda: pipeline.run(question)):
                if kind == "sentence":
                    # Only sentences the guards have already cleared arrive here.
                    shown.append(str(payload))
                    body.markdown(" ".join(shown))
                elif kind == "reply":
                    reply = payload  # type: ignore[assignment]

        assert reply is not None
        # Overwrite the streamed text with the finished reply. This is also how a
        # retraction happens: the placeholder is replaced wholesale, so text that
        # failed a guard does not linger on screen next to its replacement.
        body.empty()
        render_reply(reply)

    S.turns().append(S.Turn(question=question, reply=reply))
