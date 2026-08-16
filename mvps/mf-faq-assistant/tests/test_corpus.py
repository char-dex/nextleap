"""Chunking, tagging, dedupe, and snapshot loading (E-31 … E-40, E-75 … E-94)."""

import json

import numpy as np
import pytest

from app.core.exceptions import CorpusError
from app.corpus.chunking import (
    build_chunks,
    deduplicate,
    narrow_schemes,
    starts_new_section,
    strip_patterns,
    tag_facts,
)
from app.corpus.loader import load_corpus
from app.models.schemas import Chunk, FactType, Manifest, SchemeId

TICKER = "HDFC Flexi Cap Fund 5Y : 18.44% HDFC Mid Cap Fund 10Y : 20.69%"
STRIP = [r"(?i)\b\d{1,2}Y\s*:\s*\d+(\.\d+)?%"]

KIM_TEXT = """
Recurring Expenses

Maximum Total Expense Ratio under Regulation 52 (6):
On the first Rs.500 crores of the daily net assets - 2.25% p.a.
On the next Rs.250 crores of the daily net assets - 2.00% p.a.

Actual expenses (inclusive of GST on Management fees and additional TER) for the previous
financial year ended March 31, 2025 (Audited):
Regular Plan: 1.44% p.a.
Direct Plan: 0.78% p.a.
"""


# --- E-93: the performance ticker never becomes corpus text ------------------


def test_the_performance_ticker_is_stripped_before_chunking():
    cleaned = strip_patterns(f"{TICKER}\n\nExit Load of 1.00% within 1 year.", STRIP)
    assert "18.44" not in cleaned
    assert "20.69" not in cleaned
    assert "Exit Load of 1.00%" in cleaned


def test_a_stripped_ticker_leaves_no_return_figures_in_any_chunk():
    # Left in, these numbers would *pass* the grounding guard, because they really
    # would be in the cited chunk. Only ingest can catch them.
    chunks = build_chunks(
        "doc",
        f"{TICKER}\n\nExit Load\nAn Exit Load of 1.00% is payable within 1 year of allotment.",
        [SchemeId.FLEXI_CAP],
        [FactType.EXIT_LOAD],
        None,
        STRIP,
    )
    assert chunks
    assert all("18.44" not in c.text for c in chunks)


# --- E-94: the right document containing a plausible wrong number ------------


def test_the_audited_expense_ratio_survives_and_the_slab_ceiling_does_not():
    chunks = build_chunks(
        "hdfc-kim", KIM_TEXT, [SchemeId.FLEXI_CAP], [FactType.EXPENSE_RATIO], None, []
    )
    tagged = [c for c in chunks if FactType.EXPENSE_RATIO in c.fact_types]
    assert tagged, "the audited figure must remain answerable"
    text = " ".join(c.text for c in tagged)
    assert "1.44" in text and "0.78" in text
    # The Regulation 52(6) ceilings are real, published, about the same scheme, in
    # the same document -- and not this scheme's expense ratio.
    assert "2.25" not in text
    assert "Regulation 52" not in text


def test_a_section_start_is_never_merged_backwards():
    # This merge is what nearly lost the audited figure: a short block following the
    # slab table was folded into it and stripped of its fact type along with it.
    assert starts_new_section("Actual expenses (inclusive of GST) for the previous year:")
    assert starts_new_section("Exit Load")
    assert not starts_new_section("and any amount thereafter.")


# --- scheme narrowing (the wrong-scheme failure) -----------------------------


def test_a_chunk_naming_one_scheme_is_narrowed_to_it():
    doc_schemes = [SchemeId.FLEXI_CAP, SchemeId.LARGE_CAP, SchemeId.MID_CAP]
    assert narrow_schemes("HDFC Mid Cap Fund exit load of 1.00%", doc_schemes) == [SchemeId.MID_CAP]


def test_a_chunk_naming_no_scheme_keeps_the_documents_schemes():
    doc_schemes = [SchemeId.ELSS]
    assert narrow_schemes("An exit load may be charged on redemption.", doc_schemes) == [
        SchemeId.ELSS
    ]


def test_narrowing_never_introduces_a_scheme_the_document_is_not_about():
    assert narrow_schemes("HDFC Mid Cap Fund", [SchemeId.ELSS]) == [SchemeId.ELSS]


# --- fact tagging -----------------------------------------------------------


def test_tagging_keeps_only_what_the_passage_can_answer():
    tags = tag_facts(
        "An Exit Load of 1.00% is payable if Units are redeemed within 1 year.",
        [FactType.EXIT_LOAD, FactType.RISKOMETER, FactType.BENCHMARK],
    )
    assert tags == [FactType.EXIT_LOAD]


def test_untagged_passages_carry_nothing():
    assert tag_facts("Mutual fund investments are subject to market risks.", []) == []


# --- dedupe (E-39) ----------------------------------------------------------


def test_duplicate_text_keeps_the_more_citable_source():
    text = "An Exit Load of 1.00% is payable if Units are redeemed within 1 year."
    scheme_page = Chunk(chunk_id="page#1", doc_id="page", text=text)
    factsheet = Chunk(chunk_id="sheet#1", doc_id="sheet", text=text)
    kept = deduplicate([factsheet, scheme_page], priority={"page": 1, "sheet": 3})
    assert [c.chunk_id for c in kept] == ["page#1"]


def test_identical_text_for_two_schemes_is_never_deduplicated():
    # Four schemes from one AMC share boilerplate word for word. Deduplicating on
    # text alone deleted Mid Cap's exit-load chunk because Flexi Cap's was seen
    # first -- and a Mid Cap question would then have cited the Flexi Cap page.
    text = "An Exit Load of 1.00% is payable if Units are redeemed within 1 year."
    flexi = Chunk(chunk_id="a#1", doc_id="a", text=text, schemes=[SchemeId.FLEXI_CAP])
    mid = Chunk(chunk_id="b#1", doc_id="b", text=text, schemes=[SchemeId.MID_CAP])
    kept = deduplicate([flexi, mid], priority={"a": 1, "b": 1})
    assert {c.chunk_id for c in kept} == {"a#1", "b#1"}


def test_the_same_scheme_and_plan_still_deduplicate():
    text = "An Exit Load of 1.00% is payable if Units are redeemed within 1 year."
    page = Chunk(chunk_id="p#1", doc_id="p", text=text, schemes=[SchemeId.FLEXI_CAP], plan="direct")
    kim = Chunk(chunk_id="k#1", doc_id="k", text=text, schemes=[SchemeId.FLEXI_CAP], plan="direct")
    assert len(deduplicate([page, kim], priority={"p": 1, "k": 2})) == 1


def test_dedupe_leaves_distinct_chunks_alone():
    a = Chunk(chunk_id="a#1", doc_id="a", text="Exit load is 1.00% within 1 year.")
    b = Chunk(chunk_id="b#1", doc_id="b", text="The riskometer is Very High.")
    assert len(deduplicate([a, b], priority={"a": 1, "b": 2})) == 2


# --- loading (E-31, E-32, E-35) ---------------------------------------------


def _write_snapshot(tmp_path, *, n_chunks=2, model_id=None, dim=None, vectors=None):
    chunks = [
        {"chunk_id": f"d#{i}", "doc_id": "d", "text": f"passage {i} about exit load"}
        for i in range(n_chunks)
    ]
    docs = [
        {
            "doc_id": "d",
            "url": "https://www.hdfcfund.com/x",
            "title": "Doc",
            "publisher": "hdfc_mf",
            "doc_type": "scheme_page",
            "schemes": ["hdfc_flexi_cap"],
            "fact_types": ["exit_load"],
            "fetched_at": "2026-08-03",
        }
    ]
    (tmp_path / "snapshot.json").write_text(json.dumps({"documents": docs, "chunks": chunks}))
    (tmp_path / "manifest.json").write_text(
        Manifest(
            built_at="2026-08-03",
            ingest_version=1,
            n_docs=1,
            n_chunks=n_chunks,
            embedding_model_id=model_id,
            embedding_dim=dim,
        ).model_dump_json()
    )
    if vectors is not None:
        np.save(tmp_path / "vectors.f16.npy", vectors)
    return tmp_path


def test_a_missing_snapshot_names_the_command_that_builds_one(tmp_path):
    with pytest.raises(CorpusError) as excinfo:
        load_corpus(tmp_path)
    assert "scripts/ingest.py" in str(excinfo.value)


def test_a_snapshot_without_vectors_loads_and_runs_on_bm25(tmp_path):
    corpus = _write_snapshot(tmp_path)
    loaded = load_corpus(corpus)
    assert len(loaded.chunks) == 2
    assert not loaded.dense_available
    assert loaded.dense_disabled_reason is None  # absent is normal, not an error


def test_a_manifest_that_disagrees_with_the_snapshot_is_refused(tmp_path):
    _write_snapshot(tmp_path, n_chunks=2)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["n_chunks"] = 5
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CorpusError):
        load_corpus(tmp_path)


def test_vectors_from_another_model_disable_dense_retrieval_loudly(tmp_path):
    # The dangerous case: comparing vectors from two models produces plausible
    # cosine scores and silently random retrieval. BM25-only is a working app.
    corpus = _write_snapshot(
        tmp_path,
        model_id="BAAI/bge-m3",
        dim=4,
        vectors=np.zeros((2, 4), dtype="float16"),
    )
    loaded = load_corpus(corpus, expected_embedding_model="some/other-model")
    assert not loaded.dense_available
    assert "bge-m3" in loaded.dense_disabled_reason


def test_vectors_of_the_wrong_length_disable_dense_retrieval(tmp_path):
    corpus = _write_snapshot(
        tmp_path,
        n_chunks=2,
        model_id="BAAI/bge-m3",
        dim=4,
        vectors=np.zeros((7, 4), dtype="float16"),
    )
    loaded = load_corpus(corpus, expected_embedding_model="BAAI/bge-m3")
    assert not loaded.dense_available
    assert "different runs" in loaded.dense_disabled_reason


def test_matching_vectors_are_used(tmp_path):
    corpus = _write_snapshot(
        tmp_path,
        model_id="BAAI/bge-m3",
        dim=4,
        vectors=np.ones((2, 4), dtype="float16"),
    )
    loaded = load_corpus(corpus, expected_embedding_model="BAAI/bge-m3")
    assert loaded.dense_available
    assert loaded.vectors.shape == (2, 4)
    assert loaded.chunk("d#0") is not None
    assert loaded.publisher_map()["d"].value == "hdfc_mf"
