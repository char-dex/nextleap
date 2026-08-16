"""Router and answerer against a fake client (E-11, E-30, E-55, E-56, E-66)."""

import pytest

from app.agents.answerer import parse_grounding
from app.agents.prompts import FENCE_CLOSE, FENCE_OPEN, answer_user, grounding_user, router_user
from app.agents.router import parse_verdict
from app.models.schemas import Chunk, FactType, SchemeId

CHUNK = Chunk(
    chunk_id="hdfc-flexi-cap-direct#9",
    doc_id="hdfc-flexi-cap-direct",
    text="Exit Load -- an Exit Load of 1.00% is payable if Units are redeemed within 1 year.",
    schemes=[SchemeId.FLEXI_CAP],
    fact_types=[FactType.EXIT_LOAD],
)


# --- parsing what free-tier models actually return (E-66) --------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"intent": "factual"}',
        '```json\n{"intent": "factual"}\n```',
        'Here is the classification:\n{"intent": "factual"}\nHope that helps.',
        '  \n {"intent":"factual","scheme_hint":null}  ',
    ],
)
def test_router_json_survives_the_wrappers_models_add(raw):
    verdict = parse_verdict(raw)
    assert verdict is not None
    assert verdict.intent == "factual"


@pytest.mark.parametrize("raw", ["", "no json here", '{"intent": "sell_everything"}', "{"])
def test_unusable_router_output_is_none_not_a_guess(raw):
    # None falls back to the rules pass, which already decided the obvious cases.
    assert parse_verdict(raw) is None


def test_grounding_parses_a_null_citation_as_a_real_answer():
    # E-56: "no passage supports this" is a correct outcome, not a failure.
    grounding = parse_grounding('{"citation_chunk_id": null, "supporting_quote": ""}')
    assert grounding is not None
    assert grounding.citation_chunk_id is None


def test_grounding_parses_a_fenced_response():
    grounding = parse_grounding(
        '```json\n{"citation_chunk_id": "a#1", "supporting_quote": "an Exit Load of 1.00%"}\n```'
    )
    assert grounding.citation_chunk_id == "a#1"


# --- prompts -----------------------------------------------------------------


def test_retrieved_text_is_always_fenced_as_data():
    # The injection vector that applies to a RAG app is the corpus, not the user.
    prompt = grounding_user("what is the exit load?", [CHUNK])
    assert FENCE_OPEN in prompt and FENCE_CLOSE in prompt
    assert CHUNK.text in prompt
    assert f"id={CHUNK.chunk_id}" in prompt


def test_the_phrasing_call_is_shown_exactly_one_passage():
    # It cannot cite, because it is never given a choice; it cannot mix sources,
    # because it is shown one.
    prompt = answer_user("what is the exit load?", CHUNK)
    assert prompt.count(FENCE_OPEN) == 1


def test_the_router_prompt_states_the_expansion_limit():
    assert "2 expansions" in router_user("q", 2)


def test_the_router_system_prompt_lists_scope_and_near_misses():
    from app.agents.prompts import ROUTER_SYSTEM

    for scheme in SchemeId:
        assert scheme.value in ROUTER_SYSTEM
    # The near-miss pair is what the router most needs to get right.
    assert "Is the ELSS lock-in 3 years?" in ROUTER_SYSTEM
    assert "worth it" in ROUTER_SYSTEM


def test_the_answer_prompt_forbids_links_and_dates():
    from app.agents.prompts import ANSWER_SYSTEM

    assert "No links" in ANSWER_SYSTEM
    assert "must appear in the passage" in ANSWER_SYSTEM
