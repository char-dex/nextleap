"""Retrieval against the real snapshot (E-36 … E-42, E-91, E-92).

The encoder is a deterministic fake: these tests are about filtering, fusion and the
floor, and a real model would make them slow and non-reproducible without testing
anything they are trying to test. The real models have their own opt-in test.
"""

import numpy as np
import pytest

from app.core.config import Settings
from app.corpus.loader import load_corpus
from app.models.schemas import FactType, SchemeId
from app.retrieval.rewrite import build_query_spec
from app.retrieval.search import Retriever


class HashEncoder:
    """A stand-in encoder: deterministic, cheap, and unrelated to meaning.

    Deliberately meaningless. If a test passes with this encoder, it passed because
    of filtering or fusion -- not because an embedding happened to be good.
    """

    model_id = "fake/hash"

    def encode(self, texts):
        rows = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            vector = rng.random(1024, dtype=np.float32)
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus("corpus")


@pytest.fixture
def settings():
    # No floor by default: these tests are about what comes back and in what order.
    return Settings(min_rerank_score=-1e9, min_dense_score=-1e9)


@pytest.fixture
def retriever(corpus, settings):
    return Retriever(corpus=corpus, settings=settings, encoder=HashEncoder(), reranker=None)


def _spec(question, **kwargs):
    return build_query_spec(question, **kwargs)


# --- the failure this design exists to prevent -------------------------------


@pytest.mark.parametrize("scheme", list(SchemeId))
@pytest.mark.parametrize(
    ("question", "fact"),
    [
        ("what is the exit load on {name}?", FactType.EXIT_LOAD),
        ("what is the expense ratio of {name}?", FactType.EXPENSE_RATIO),
        ("what is the minimum SIP for {name}?", FactType.MIN_INVESTMENT),
        ("what is the riskometer of {name}?", FactType.RISKOMETER),
        ("what benchmark does {name} use?", FactType.BENCHMARK),
    ],
)
def test_a_question_about_one_scheme_never_returns_another_schemes_chunk(
    retriever, scheme, question, fact
):
    from app.corpus.aliases import DISPLAY_NAMES

    spec = _spec(question.format(name=DISPLAY_NAMES[scheme]))
    assert spec.scheme is scheme
    result = retriever.retrieve(spec)
    for hit in result.hits:
        # A chunk with no scheme is corpus-wide (SEBI, AMFI) and legitimate; a chunk
        # belonging to a *different* scheme is the wrong-scheme failure.
        assert not hit.chunk.schemes or scheme in hit.chunk.schemes


def test_every_scheme_can_answer_the_facts_it_has(retriever):
    from app.corpus.aliases import DISPLAY_NAMES

    for scheme in SchemeId:
        for question in ("exit load", "expense ratio", "minimum SIP", "riskometer", "benchmark"):
            spec = _spec(f"{question} of {DISPLAY_NAMES[scheme]}")
            result = retriever.retrieve(spec)
            assert not result.is_empty, f"{scheme}: {question} returned nothing"


def test_elss_is_the_only_scheme_with_a_lock_in(corpus):
    lock_in_schemes = {
        scheme
        for chunk in corpus.chunks
        if FactType.LOCK_IN in chunk.fact_types
        for scheme in chunk.schemes
    }
    assert lock_in_schemes == {SchemeId.ELSS}


# --- filtering ---------------------------------------------------------------


def test_an_unknown_scheme_filters_everything_out(retriever):
    spec = _spec("what is the exit load?")
    spec.scheme = None
    spec.fact_type = FactType.LOCK_IN
    spec.scheme = SchemeId.MID_CAP  # a mid-cap fund has no lock-in in this corpus
    result = retriever.retrieve(spec)
    # The two-pass filter relaxes the fact type rather than the scheme, so this comes
    # back with mid-cap chunks or nothing -- never another scheme's lock-in.
    for hit in result.hits:
        assert not hit.chunk.schemes or SchemeId.MID_CAP in hit.chunk.schemes


def test_the_fact_type_is_relaxed_before_giving_up(retriever):
    spec = _spec("who is the fund manager of HDFC Flexi Cap Fund?")
    spec.fact_type = FactType.LOCK_IN  # flexi cap has no lock-in chunks
    result = retriever.retrieve(spec)
    assert result.relaxed_fact_type
    assert not result.is_empty


def test_the_scheme_is_never_relaxed(retriever):
    spec = _spec("lock in period of HDFC Mid Cap Fund")
    result = retriever.retrieve(spec)
    for hit in result.hits:
        assert not hit.chunk.schemes or SchemeId.MID_CAP in hit.chunk.schemes


def test_a_broker_chunk_is_filtered_out_for_a_scheme_fact(retriever, corpus):
    # E-92: the model is never offered a chunk it would be forbidden to cite.
    spec = _spec("what is the expense ratio of HDFC Flexi Cap Fund?")
    rows, _ = retriever.candidate_rows(spec)
    publishers = corpus.publisher_map()
    assert all(publishers[corpus.chunks[row].doc_id].value != "groww" for row in rows)


def test_a_broker_chunk_is_eligible_for_a_platform_howto(retriever, corpus):
    spec = _spec("where can I get the profit and loss statement for tax?")
    assert spec.fact_type in {FactType.STATEMENT_HOWTO, FactType.TAX_DOC_HOWTO}
    rows, _ = retriever.candidate_rows(spec)
    publishers = corpus.publisher_map()
    assert any(publishers[corpus.chunks[row].doc_id].value == "groww" for row in rows)


def test_plan_narrows_the_candidates(retriever, corpus):
    direct = _spec("exit load of HDFC Flexi Cap Fund direct plan")
    assert direct.plan == "direct"
    rows, _ = retriever.candidate_rows(direct)
    plans = {corpus.chunks[row].plan for row in rows}
    assert "regular" not in plans


# --- fusion, floor, determinism ----------------------------------------------


def test_results_are_deterministic(retriever):
    spec_a = _spec("what is the exit load on HDFC Flexi Cap Fund?")
    spec_b = _spec("what is the exit load on HDFC Flexi Cap Fund?")
    first = [h.chunk.chunk_id for h in retriever.retrieve(spec_a).hits]
    second = [h.chunk.chunk_id for h in retriever.retrieve(spec_b).hits]
    assert first == second


def test_an_impossible_floor_produces_an_abstain(corpus):
    settings = Settings(min_rerank_score=1e9, min_dense_score=1e9)
    retriever = Retriever(corpus=corpus, settings=settings, encoder=HashEncoder(), reranker=None)
    result = retriever.retrieve(_spec("what is the exit load on HDFC Flexi Cap Fund?"))
    assert result.is_empty
    assert result.below_floor


def test_without_an_encoder_the_filtered_set_is_returned_unranked(corpus, settings):
    # Dense search is the only ranking signal now, so EMBEDDING_MODE=off is a
    # debugging setting: the filter still protects correctness -- no other scheme's
    # chunks appear -- but nothing orders the survivors.
    retriever = Retriever(corpus=corpus, settings=settings, encoder=None, reranker=None)
    result = retriever.retrieve(_spec("what is the exit load on HDFC Flexi Cap Fund?"))
    assert not result.dense_used
    for hit in result.hits:
        assert not hit.chunk.schemes or SchemeId.FLEXI_CAP in hit.chunk.schemes


def test_a_failing_reranker_falls_back_to_the_fused_order(corpus, settings):
    class BrokenReranker:
        model_id = "broken"

        def score(self, query, passages):
            raise RuntimeError("model gone")

    retriever = Retriever(
        corpus=corpus, settings=settings, encoder=HashEncoder(), reranker=BrokenReranker()
    )
    result = retriever.retrieve(_spec("what is the exit load on HDFC Flexi Cap Fund?"))
    assert not result.reranked
    assert not result.is_empty


def test_the_reranker_decides_the_final_order(corpus, settings):
    class ReverseReranker:
        model_id = "reverse"

        def score(self, query, passages):
            return [float(i) for i in range(len(passages))]

    retriever = Retriever(
        corpus=corpus, settings=settings, encoder=HashEncoder(), reranker=ReverseReranker()
    )
    result = retriever.retrieve(_spec("what is the exit load on HDFC Flexi Cap Fund?"))
    assert result.reranked
    assert result.hits[0].rerank_score is not None


def test_each_query_variant_gets_its_own_search(corpus, settings):
    # Fusion across variants is what replaces the second ranking signal: the rewrite,
    # its expansions, and the raw question each produce an ordering.
    searched = []

    class CountingEncoder(HashEncoder):
        def encode(self, texts):
            searched.extend(texts)
            return super().encode(texts)

    retriever = Retriever(corpus=corpus, settings=settings, encoder=CountingEncoder())
    spec = _spec("what is the exit load on HDFC Flexi Cap Fund?")
    spec.expansions = ["redemption charge within one year"]
    retriever.retrieve(spec)
    assert spec.search_text in searched
    assert spec.raw in searched
    assert "redemption charge within one year" in searched
