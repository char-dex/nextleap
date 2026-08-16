"""Boundary types: closed vocabularies, and the one reply shape that is forbidden."""

from datetime import date

import pytest
from pydantic import ValidationError

from app.models.schemas import (
    DOC_TYPE_PRIORITY,
    FACTUAL_OUTCOMES,
    PLATFORM_FACTS,
    AssistantReply,
    Chunk,
    Citation,
    DocType,
    FactType,
    Grounding,
    Manifest,
    Outcome,
    Publisher,
    QuerySpec,
    RetrievalHit,
    RouterVerdict,
    SchemeId,
    SourceDoc,
)


def _citation() -> Citation:
    return Citation(
        url="https://www.hdfcfund.com/explore/mutual-funds/hdfc-flexi-cap-fund/direct",
        title="HDFC Flexi Cap Fund — Direct Plan",
        publisher=Publisher.HDFC_MF,
        doc_id="hdfc-flexi-cap-direct",
        chunk_id="hdfc-flexi-cap-direct#3",
    )


def test_scheme_vocabulary_is_exactly_the_four_in_scope():
    assert {s.value for s in SchemeId} == {
        "hdfc_flexi_cap",
        "hdfc_large_cap",
        "hdfc_elss",
        "hdfc_mid_cap",
    }


def test_platform_facts_are_the_only_ones_a_broker_may_be_cited_for():
    assert {FactType.STATEMENT_HOWTO, FactType.TAX_DOC_HOWTO} == PLATFORM_FACTS
    assert FactType.EXPENSE_RATIO not in PLATFORM_FACTS


def test_every_doc_type_has_a_tie_break_priority():
    # A doc type missing from the order would make citation choice arbitrary for it.
    assert set(DOC_TYPE_PRIORITY) == set(DocType)


def test_only_answer_and_degraded_state_facts():
    assert {Outcome.ANSWER, Outcome.DEGRADED} == FACTUAL_OUTCOMES


def test_reply_requires_a_citation_when_it_states_a_fact():
    for outcome in FACTUAL_OUTCOMES:
        with pytest.raises(ValidationError):
            AssistantReply(outcome=outcome, text="The exit load is 1.00%.")
        ok = AssistantReply(outcome=outcome, text="The exit load is 1.00%.", citation=_citation())
        assert ok.citation is not None


def test_template_outcomes_need_no_citation():
    reply = AssistantReply(outcome=Outcome.REFUSE_ADVICE, text="Facts only, sorry.")
    assert reply.citation is None


def test_a_reply_must_say_something():
    with pytest.raises(ValidationError):
        AssistantReply(outcome=Outcome.META, text="   ")


def test_chunk_rejects_empty_text():
    with pytest.raises(ValidationError):
        Chunk(chunk_id="a#1", doc_id="a", text="  ")


def test_ranking_score_prefers_the_reranker_when_present():
    chunk = Chunk(chunk_id="a#1", doc_id="a", text="exit load 1.00%")
    assert RetrievalHit(chunk=chunk, fused_score=0.2).ranking_score == 0.2
    assert RetrievalHit(chunk=chunk, fused_score=0.2, rerank_score=0.9).ranking_score == 0.9
    # Zero is a real reranker score, not "absent" -- the floor has to see it.
    assert RetrievalHit(chunk=chunk, fused_score=0.8, rerank_score=0.0).ranking_score == 0.0


def test_grounding_can_say_nothing_supports_this():
    assert Grounding().citation_chunk_id is None


def test_router_verdict_rejects_an_intent_outside_the_set():
    with pytest.raises(ValidationError):
        RouterVerdict(intent="buy_it_now")


def test_source_doc_and_manifest_round_trip():
    doc = SourceDoc(
        doc_id="hdfc-flexi-cap-kim",
        url="https://files.hdfcfund.com/s3fs-public/KIM/x.pdf",
        title="KIM",
        publisher=Publisher.HDFC_MF,
        doc_type=DocType.KIM,
        schemes=[SchemeId.FLEXI_CAP],
        fact_types=[FactType.EXPENSE_RATIO],
        fetched_at=date(2026, 8, 3),
    )
    assert SourceDoc.model_validate_json(doc.model_dump_json()) == doc
    manifest = Manifest(built_at=date(2026, 8, 3), ingest_version=1, n_docs=24, n_chunks=300)
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_query_spec_defaults_to_knowing_nothing():
    spec = QuerySpec(raw="what is the exit load?", search_text="what is the exit load?")
    assert spec.scheme is None
    assert spec.scheme_source == "none"
    assert not spec.mentions_multiple_schemes
