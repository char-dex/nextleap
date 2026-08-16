"""The two generation calls: ground first, then phrase.

Splitting them is what makes streaming compatible with never showing an unverified
claim.

* **Call A, grounding.** Not streamed, small. Given the reranked candidates, it names
  the one passage that answers the question and quotes the span that says so. G-5,
  G-6 and G-8 settle here, before a single token of prose exists.
* **Call B, phrasing.** Streamed, and given *only* the passage Call A chose. It
  cannot cite, because it is not shown a choice; it cannot mix sources, because it is
  shown one.

The split buys three things beyond streaming: a smaller prompt for the hard part
(picking the right passage), a citation verified before any prose exists, and a
phrasing step that cannot invent a source it was never given.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from app.agents.client import build_options, get_chat_client, structured_response_format
from app.core.config import Settings
from app.core.logging import get_logger
from app.models.schemas import Chunk, Grounding

logger = get_logger(__name__)


async def ground(question: str, chunks: list[Chunk], settings: Settings) -> Grounding | None:
    """Ask which passage answers the question, and for the span that says so.

    Returns:
        The grounding, or `None` when the provider failed. A `Grounding` whose
        `citation_chunk_id` is `None` is a *successful* call reporting that nothing
        supports the question -- a correct outcome, and one call cheaper than
        discovering it downstream.
    """
    from app.agents.prompts import GROUNDING_SYSTEM, grounding_user

    client = get_chat_client()
    agent = client.as_agent(instructions=GROUNDING_SYSTEM, name="grounding")
    options = build_options(
        response_format=structured_response_format(Grounding),
        max_tokens=settings.grounding_max_tokens,
    )
    if settings.deterministic_steps:
        options["temperature"] = 0.0

    try:
        response = await agent.run(grounding_user(question, chunks), options=options)
    except Exception as exc:  # noqa: BLE001 -- the caller degrades to an extract
        logger.error("Grounding call failed: %s", exc)
        return None

    return parse_grounding(_text_of(response))


def parse_grounding(raw: str) -> Grounding | None:
    """Parse Call A's JSON, tolerating markdown fences and stray prose."""
    if not raw:
        return None
    text = raw.strip()
    if "```" in text:
        text = text.split("```")[1].removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return Grounding.model_validate(json.loads(text[start : end + 1]))
    except Exception as exc:  # noqa: BLE001
        logger.error("Grounding call returned unusable JSON: %s", exc)
        return None


async def phrase(
    question: str, chunk: Chunk, settings: Settings, plan_note: str = ""
) -> AsyncIterator[str]:
    """Stream the answer, constrained to one passage.

    Yields:
        Text deltas. The caller buffers them into sentences and validates each one
        before it reaches the screen; closing this iterator early cancels the
        underlying stream, which is what makes the sentence cap a real stop rather
        than a decision to discard tokens already paid for.
    """
    from app.agents.prompts import ANSWER_SYSTEM, answer_user

    client = get_chat_client()
    agent = client.as_agent(instructions=ANSWER_SYSTEM, name="answerer")
    options = build_options(max_tokens=settings.answer_max_tokens)

    # `run(..., stream=True)` returns a ResponseStream rather than an awaitable --
    # streaming is a mode of the same method, not a separate one.
    stream = agent.run(answer_user(question, chunk, plan_note), stream=True, options=options)
    async for update in stream:
        delta = _delta_of(update)
        if delta:
            yield delta


def _delta_of(update: object) -> str:
    """Pull the new text out of one streaming update.

    Content parts are concatenated with no separator: a framework `text` accessor
    that joins with a space turns a streamed "Hel" + "lo" into "Hel lo".
    """
    contents = getattr(update, "contents", None)
    if contents:
        return "".join(
            piece
            for piece in (getattr(c, "text", None) for c in contents)
            if isinstance(piece, str)
        )
    text = getattr(update, "text", None)
    return text if isinstance(text, str) else ""


def _text_of(response: object) -> str:
    """Concatenate a non-streamed response's content parts."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    parts: list[str] = []
    for message in getattr(response, "messages", None) or []:
        for content in getattr(message, "contents", []) or []:
            piece = getattr(content, "text", None)
            if isinstance(piece, str):
                parts.append(piece)
    return "".join(parts)
