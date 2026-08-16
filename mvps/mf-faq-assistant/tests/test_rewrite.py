"""Scheme/fact resolution and rules-mode rewriting (E-05 … E-15, G-11)."""

from pathlib import Path

import pytest
import yaml

from app.corpus.aliases import (
    DISPLAY_NAMES,
    SCHEME_ALIASES,
    detect_fact_types,
    detect_plan,
    detect_schemes,
    mentions_out_of_corpus_scheme,
    normalise,
)
from app.models.schemas import FactType, SchemeId
from app.retrieval.rewrite import (
    apply_model_rewrite,
    build_query_spec,
    secondary_fact_types,
    vet_rewrite,
)

# --- the tables agree with the corpus they were written for -----------------


def test_alias_table_matches_sources_yaml():
    # Two files naming the same four schemes is two chances to be wrong. This is the
    # check that keeps ingest's vocabulary and the app's vocabulary the same one.
    spec = yaml.safe_load((Path("corpus") / "sources.yaml").read_text())
    assert set(spec["schemes"]) == {s.value for s in SchemeId}
    for scheme_id, entry in spec["schemes"].items():
        scheme = SchemeId(scheme_id)
        assert entry["display_name"] == DISPLAY_NAMES[scheme]
        for alias in entry["aliases"]:
            assert detect_schemes(alias) == [scheme], f"{alias} did not resolve to {scheme}"


def test_every_scheme_resolves_from_each_of_its_aliases():
    for scheme, aliases in SCHEME_ALIASES.items():
        for alias in aliases:
            assert detect_schemes(f"what is the exit load on {alias}?") == [scheme]


# --- scheme resolution (E-05, E-08, E-09, E-10) -----------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("EXPNSE RATIO FLEXICAP", [SchemeId.FLEXI_CAP]),
        ("hdfc top 100 exit load", [SchemeId.LARGE_CAP]),
        ("HDFC Mid-Cap Opportunities riskometer", [SchemeId.MID_CAP]),
        ("elss lock in", [SchemeId.ELSS]),
        ("what is the exit load?", []),
    ],
)
def test_scheme_detection(text, expected):
    assert detect_schemes(text) == expected


def test_renamed_schemes_still_resolve_from_their_old_names():
    # The AMC renamed two schemes; users and older documents still use the old names,
    # so an old name must resolve rather than abstain.
    assert detect_schemes("HDFC Top 100 Fund") == [SchemeId.LARGE_CAP]
    assert detect_schemes("HDFC Mid-Cap Opportunities Fund") == [SchemeId.MID_CAP]


def test_a_longer_alias_wins_over_the_one_inside_it():
    assert detect_schemes("hdfc mid cap opportunities fund") == [SchemeId.MID_CAP]


def test_two_schemes_are_both_seen_in_order():
    assert detect_schemes("flexi cap vs top 100") == [SchemeId.FLEXI_CAP, SchemeId.LARGE_CAP]


@pytest.mark.parametrize(
    "text",
    ["SBI Bluechip expense ratio", "what about HDFC Small Cap", "parag parikh flexi cap"],
)
def test_out_of_corpus_schemes_are_recognised_as_such(text):
    assert mentions_out_of_corpus_scheme(text)


def test_in_scope_questions_are_not_flagged_out_of_corpus():
    assert not mentions_out_of_corpus_scheme("HDFC Flexi Cap Fund exit load")


# --- fact types (E-06, E-07, E-13) ------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what is the expense ratio", FactType.EXPENSE_RATIO),
        ("what do I pay every year to hold this", FactType.EXPENSE_RATIO),
        ("any penalty if I sell within 6 months", FactType.EXIT_LOAD),
        ("how long is the money locked up", FactType.LOCK_IN),
        ("minimum SIP amount", FactType.MIN_INVESTMENT),
        ("how little can i start with", FactType.MIN_INVESTMENT),
        ("what does the riskometer say", FactType.RISKOMETER),
        ("which index is it benchmarked against", FactType.BENCHMARK),
        ("how do I download my capital gains statement", FactType.TAX_DOC_HOWTO),
        ("where can I download the account statement", FactType.STATEMENT_HOWTO),
        ("who is the fund manager", FactType.SCHEME_IDENTITY),
    ],
)
def test_fact_type_detection(text, expected):
    assert detect_fact_types(text)[0] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("expense ratio kitna hai", FactType.EXPENSE_RATIO),
        ("kitne se shuru kar sakte hain", FactType.MIN_INVESTMENT),
        ("exit load kitna hai", FactType.EXIT_LOAD),
    ],
)
def test_hinglish_phrasings_route(text, expected):
    assert detect_fact_types(text)[0] == expected


def test_a_two_fact_question_answers_the_first_and_reports_the_rest():
    raw = "What's the TER and the exit load for flexi cap?"
    assert detect_fact_types(raw)[0] == FactType.EXPENSE_RATIO
    assert secondary_fact_types(raw) == [FactType.EXIT_LOAD]


def test_unsupported_facts_resolve_to_nothing():
    # AUM and portfolio turnover are real questions this app does not answer; they
    # must produce no fact type so the pipeline abstains rather than guessing.
    assert detect_fact_types("what is the AUM") == []
    assert detect_fact_types("what is the portfolio turnover ratio") == []


# --- plan (E-14, E-15) ------------------------------------------------------


def test_plan_detection():
    assert detect_plan("expense ratio of the direct plan") == "direct"
    assert detect_plan("regular plan exit load") == "regular"
    assert detect_plan("what is the expense ratio") is None
    # Naming both is as unspecified as naming neither.
    assert detect_plan("direct vs regular") is None


# --- carry-over (E-11, E-12) ------------------------------------------------


def test_an_explicit_mention_beats_the_carried_scheme():
    spec = build_query_spec("exit load on top 100?", carried_scheme=SchemeId.FLEXI_CAP)
    assert spec.scheme == SchemeId.LARGE_CAP
    assert spec.scheme_source == "explicit"


def test_carry_over_fills_in_a_pronoun_question():
    spec = build_query_spec("what about its exit load?", carried_scheme=SchemeId.FLEXI_CAP)
    assert spec.scheme == SchemeId.FLEXI_CAP
    assert spec.scheme_source == "carried"
    # The carried scheme lands in the search text, not only in the filter, or dense
    # retrieval would be searching for "its exit load".
    assert "HDFC Flexi Cap Fund" in spec.search_text


def test_no_scheme_and_nothing_carried_stays_unresolved():
    spec = build_query_spec("what is the exit load?")
    assert spec.scheme is None
    assert spec.scheme_source == "none"


# --- canonicalisation -------------------------------------------------------


def test_canonicalisation_adds_corpus_vocabulary_for_a_colloquial_question():
    spec = build_query_spec("what do I pay every year for flexi cap?")
    assert "HDFC Flexi Cap Fund" in spec.search_text
    assert "total expense ratio" in spec.search_text.lower()


def test_filler_is_dropped_but_the_question_survives():
    spec = build_query_spec("Hi, can you please tell me the minimum SIP for elss?")
    lowered = spec.search_text.lower()
    assert "minimum sip" in lowered
    assert " please " not in f" {lowered} "


# --- G-11: a rewrite may paraphrase, never re-aim ---------------------------


def test_rewrite_introducing_another_scheme_is_rejected():
    spec = build_query_spec("what is the exit load on flexi cap?")
    assert not vet_rewrite(spec, "exit load of HDFC Top 100 Fund")


def test_rewrite_changing_the_fact_type_is_rejected():
    spec = build_query_spec("what is the exit load on flexi cap?")
    assert not vet_rewrite(spec, "expense ratio of HDFC Flexi Cap Fund")


def test_a_faithful_paraphrase_is_accepted():
    spec = build_query_spec("what is the exit load on flexi cap?")
    assert vet_rewrite(spec, "HDFC Flexi Cap Fund redemption charge within one year")


def test_apply_model_rewrite_keeps_the_good_and_drops_the_bad():
    spec = build_query_spec("what is the exit load on flexi cap?")
    before = spec.search_text
    spec = apply_model_rewrite(
        spec,
        rewritten="HDFC Flexi Cap Fund exit load on redemption",
        expansions=[
            "charge when redeeming HDFC Flexi Cap Fund units",  # fine
            "HDFC Mid Cap Fund exit load",  # re-aims: dropped
            "",  # empty: dropped
        ],
        limit=2,
    )
    assert spec.search_text.startswith(before)
    assert len(spec.expansions) == 1
    assert "mid cap" not in spec.expansions[0].lower()


def test_normalise_strips_zero_width_characters():
    # An invisible character inside a keyword defeats a naive lexicon, and would
    # defeat an alias just as easily.
    assert normalise("flexi​cap") == "flexicap"
