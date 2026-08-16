"""Entry point.

    streamlit run streamlit_app.py

Executed top to bottom on every interaction, which is why the expensive parts live
behind `st.cache_resource` in `ui/state.py` and the models are singletons inside
`app/embeddings/`. This file's only jobs are page setup, the startup gate, and
deciding which of three screens to draw: setup error, warming up, or the app.
"""

import streamlit as st

st.set_page_config(
    page_title="Mutual Fund FAQ Assistant",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

from ui import chat, sidebar  # noqa: E402
from ui import state as S  # noqa: E402

S.init_session()

with st.spinner("Warming up — loading the corpus and the retrieval models…"):
    startup = S.start_up()

if not startup.ready:
    sidebar.render_setup_error(startup)
    st.stop()

sidebar.render(startup)
chat.render_header()
sidebar.render_staleness(startup)

if not S.turns():
    chat.render_examples()

chat.render_transcript()

question = st.chat_input(
    "Ask a factual question about an HDFC scheme…",
    max_chars=startup.settings.max_question_chars,
    disabled=S.is_busy(),
)
if question:
    S.submit(question)

pending = S.take_pending()
if pending:
    try:
        chat.run_turn(startup.pipeline, pending)
    finally:
        # Always release the busy flag: a turn that raised must not leave the input
        # disabled for the rest of the session.
        S.finish()
    st.rerun()
