"""The router call: classify the intent, and rewrite the query while we are there.

Folding the rewrite into the classification is deliberate. Rewriting is only ever
needed for questions the router is already being asked about, the model has already
read the question, and a second round trip would cost more latency than the rewrite
recovers in retrieval quality. Two extra fields on an existing response is the whole
feature.

Nothing here is trusted. `scheme_hint` and `fact_type_hint` are advisory -- the alias
table wins -- and the rewrite is vetted by G-11 before it reaches the search. A hint
never sets the carried scheme, because a model guess that becomes conversational
state is a wrong answer with a long tail.
"""

from __future__ import annotations

import json

from app.agents.client import build_options, get_chat_client, structured_response_format
from app.core.config import Settings
from app.core.logging import get_logger
from app.models.schemas import RouterVerdict

logger = get_logger(__name__)


async def route(question: str, settings: Settings) -> RouterVerdict | None:
    """Classify `question` and produce a rewrite.

    Returns:
        The verdict, or `None` when the provider is unavailable or returns
        something unusable. `None` means the pipeline falls back to the rules pass,
        which already decided the obvious cases without any model at all.
    """
    from app.agents.prompts import ROUTER_SYSTEM, router_user

    client = get_chat_client()
    agent = client.as_agent(
        instructions=ROUTER_SYSTEM.replace("{n}", str(settings.query_expansion_n)),
        name="router",
    )
    options = build_options(
        response_format=structured_response_format(RouterVerdict),
        max_tokens=settings.router_max_tokens,
    )
    if settings.deterministic_steps:
        options["temperature"] = 0.0

    try:
        response = await agent.run(
            router_user(question, settings.query_expansion_n), options=options
        )
    except Exception as exc:  # noqa: BLE001 -- the rules pass is the fallback
        logger.error("Router call failed: %s", exc)
        return None

    return parse_verdict(_text_of(response))


def parse_verdict(raw: str) -> RouterVerdict | None:
    """Parse the router's JSON, tolerating the wrappers models add around it.

    Free-tier models fence JSON in markdown or prepend a sentence often enough that
    refusing to look would throw away usable verdicts. The parsing is forgiving; the
    *content* is not trusted regardless, so a lenient parser costs nothing.
    """
    if not raw:
        return None
    text = raw.strip()
    if "```" in text:
        text = text.split("```")[1].removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return RouterVerdict.model_validate(json.loads(text[start : end + 1]))
    except Exception as exc:  # noqa: BLE001
        logger.error("Router returned unusable JSON: %s", exc)
        return None


def _text_of(response: object) -> str:
    """Concatenate a response's content parts.

    Framework `Message.text` accessors join parts with a space, which corrupts a
    streamed reply into "Hel lo". Concatenating with no separator is the safe form
    even for a non-streamed call.
    """
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    messages = getattr(response, "messages", None) or []
    parts: list[str] = []
    for message in messages:
        for content in getattr(message, "contents", []) or []:
            piece = getattr(content, "text", None)
            if isinstance(piece, str):
                parts.append(piece)
    return "".join(parts)
