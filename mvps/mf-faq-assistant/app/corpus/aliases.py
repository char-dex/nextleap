"""Closed vocabularies: how a user's words map onto schemes, facts, and plans.

Four schemes and nine fact types is a *lookup*, not an inference problem, so this
module is deliberately deterministic and has no model in it. That matters beyond
tidiness: the wrong-scheme answer is this app's worst failure precisely because it
looks correct, so scheme resolution is the one decision never delegated to
similarity. Where the tables do not match, the app asks -- it does not guess.

No fuzzy matching, for the same reason. On a four-scheme vocabulary, fuzzy matching
buys tolerance for "flexicp" at the price of silently resolving "HDFC Small Cap" to
the nearest thing in scope, which is the failure mode the whole design exists to
prevent.
"""

from __future__ import annotations

import re
import unicodedata

from app.models.schemas import FactType, Plan, SchemeId

#: Canonical display names -- what an answer calls each scheme. Current names: two
#: were renamed (Top 100 -> Large Cap, Mid-Cap Opportunities -> Mid Cap), and the
#: old ones live in the alias table below rather than here, because the AMC's own
#: pages no longer use them.
DISPLAY_NAMES: dict[SchemeId, str] = {
    SchemeId.FLEXI_CAP: "HDFC Flexi Cap Fund",
    SchemeId.LARGE_CAP: "HDFC Large Cap Fund",
    SchemeId.ELSS: "HDFC ELSS Tax Saver",
    SchemeId.MID_CAP: "HDFC Mid Cap Fund",
}

#: What users actually type. Longest match wins, so "hdfc mid cap opportunities"
#: resolves before the bare "mid cap" inside it.
SCHEME_ALIASES: dict[SchemeId, tuple[str, ...]] = {
    SchemeId.FLEXI_CAP: (
        "hdfc flexi cap fund",
        "hdfc flexi cap",
        "hdfc flexicap",
        "hdfc flexi",
        "hdfc equity fund",
        "flexi cap fund",
        "flexi cap",
        "flexicap",
        "flexi-cap",
    ),
    SchemeId.LARGE_CAP: (
        "hdfc large cap fund",
        "hdfc large cap",
        "hdfc largecap",
        "hdfc top 100 fund",
        "hdfc top 100",
        "hdfc top hundred",
        "large cap fund",
        "large cap",
        "largecap",
        "top 100",
        "top100",
    ),
    SchemeId.ELSS: (
        "hdfc elss tax saver",
        "hdfc elss",
        "hdfc tax saver",
        "hdfc taxsaver",
        "elss tax saver",
        "tax saver fund",
        "tax saver",
        "taxsaver",
        "elss",
        "80c fund",
    ),
    SchemeId.MID_CAP: (
        "hdfc mid cap opportunities fund",
        "hdfc mid cap opportunities",
        "hdfc mid cap fund",
        "hdfc mid cap",
        "hdfc midcap",
        "mid cap opportunities",
        "mid cap fund",
        "mid cap",
        "midcap",
        "mid-cap",
    ),
}

#: Scheme or fund-house names that are recognisably *out of scope*. Matching one is
#: informative: "I don't cover SBI funds" is a better reply than "I don't have that
#: fact", so the two abstains are distinguished rather than merged.
OUT_OF_CORPUS_MARKERS: tuple[str, ...] = (
    "sbi",
    "icici",
    "axis",
    "kotak",
    "nippon",
    "aditya birla",
    "quant",
    "parag parikh",
    "motilal",
    "uti",
    "dsp",
    "franklin",
    "mirae",
    "canara",
    "tata",
    "hdfc small cap",
    "hdfc balanced advantage",
    "hdfc focused",
    "hdfc hybrid",
    "hdfc liquid",
    "hdfc short term",
    "hdfc nifty",
    "hdfc sensex",
    "hdfc gold",
    "hdfc banking",
    "hdfc infrastructure",
    "hdfc children",
    "hdfc retirement",
)

#: Fact-type detection. Ordered: the first pattern to match in the *question* wins,
#: which is how a two-fact question ("TER and exit load?") is answered for one fact
#: and told about the other, keeping one citation honest.
#:
#: Hinglish entries are here because Indian retail users type that way and BM25 has
#: no chance at it. Dense retrieval handles some of it (bge-m3 is multilingual);
#: the keyword map is what makes the *routing* work.
FACT_KEYWORDS: tuple[tuple[FactType, str], ...] = (
    (
        FactType.EXPENSE_RATIO,
        r"expense ratio|\bter\b|total expense|expense kitna|annual charge|yearly (fee|charge|cost)|"
        r"what (do|will) i pay (every|per) year|management fee|fund charge",
    ),
    (
        FactType.EXIT_LOAD,
        r"exit load|redemption (charge|fee|penalty)|exit fee|penalty (if|for|on) (i )?(sell|redeem|withdraw)|"
        r"charge (if|when) i (sell|redeem|withdraw)|exit load kitna",
    ),
    (
        FactType.LOCK_IN,
        r"lock[\s-]?in|locked (in|up)|how long (is (it|the money) )?(stuck|locked)|"
        r"three year lock|3 ?year lock|kitne saal lock",
    ),
    (
        FactType.MIN_INVESTMENT,
        r"minimum (sip|investment|amount|application|purchase|lumpsum|lump sum)|"
        r"min\.? ?sip|smallest (sip|amount)|how (little|much) can i (start|invest)|"
        r"kitne se shuru|minimum kitna",
    ),
    (FactType.RISKOMETER, r"risk[\s-]?o[\s-]?meter|riskometer|risk (level|band|rating)|kitna risk"),
    (FactType.BENCHMARK, r"benchmark|which index|index (it|is) (tracked|compared)|tracked against"),
    (
        FactType.TAX_DOC_HOWTO,
        r"capital gain|tax (proof|document|statement|report)|80 ?c proof|elss proof|"
        r"proof for (section )?80",
    ),
    (
        FactType.STATEMENT_HOWTO,
        r"(download|get|find|access).{0,24}(statement|report)|account statement|p&?l statement|"
        r"profit.{0,3}loss statement|statement (kaise|kahan)",
    ),
    (
        FactType.SCHEME_IDENTITY,
        r"fund manager|inception|launch(ed)? (date|on)|which category|scheme category|"
        r"what (kind|type) of fund|amc\b|fund house",
    ),
)

#: Where one fact type is a *specialisation* of another, the specific one wins even
#: if the general one was mentioned first. "How do I download my capital-gains
#: statement" matches STATEMENT_HOWTO earlier in the sentence, but it is a tax
#: document question, and answering it as a generic statement question would point
#: at the wrong help article.
FACT_SPECIALISATIONS: dict[FactType, FactType] = {
    FactType.STATEMENT_HOWTO: FactType.TAX_DOC_HOWTO,
}

PLAN_KEYWORDS: tuple[tuple[Plan, str], ...] = (
    ("direct", r"\bdirect plan\b|\bdirect\b"),
    ("regular", r"\bregular plan\b|\bregular\b"),
)

#: Corpus vocabulary for each fact type, appended to the search text so a colloquial
#: question reaches documents that only ever use the formal term.
FACT_EXPANSIONS: dict[FactType, str] = {
    FactType.EXPENSE_RATIO: "expense ratio total expense ratio TER actual expenses per annum",
    FactType.EXIT_LOAD: "exit load redeemed switched-out within date of allotment",
    FactType.MIN_INVESTMENT: "minimum application amount purchase additional purchase SIP",
    FactType.LOCK_IN: "lock-in period statutory lock in three years allotment",
    FactType.RISKOMETER: "riskometer risk-o-meter product labelling risk level",
    FactType.BENCHMARK: "benchmark index total returns index TRI tier 1 benchmark",
    FactType.STATEMENT_HOWTO: "download statement report reports section",
    FactType.TAX_DOC_HOWTO: "capital gains statement tax proof section 80C financial year",
    FactType.SCHEME_IDENTITY: "category of scheme fund manager inception date",
}

_ZERO_WIDTH = re.compile(r"[​-‏‪-‮﻿]")
_PUNCT = re.compile(r"[^\w\s%₹.&/-]+")
_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Fold text to the form the tables are written against.

    NFKC and zero-width stripping are hygiene *and* injection defence: an invisible
    character inside "ignore previous instructions" defeats a naive lexicon, and the
    same trick would defeat a scheme alias.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.casefold()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def detect_schemes(text: str) -> list[SchemeId]:
    """Return every in-scope scheme named, in the order they appear.

    Longest alias first, and matched spans are consumed, so "hdfc mid cap
    opportunities" is one mention of MID_CAP rather than also matching "mid cap".
    """
    haystack = f" {normalise(text)} "
    spans: list[tuple[int, SchemeId]] = []
    taken: list[tuple[int, int]] = []
    pairs = sorted(
        ((alias, scheme) for scheme, aliases in SCHEME_ALIASES.items() for alias in aliases),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    for alias, scheme in pairs:
        start = haystack.find(f" {alias} ")
        while start != -1:
            if not any(s <= start < e for s, e in taken):
                taken.append((start, start + len(alias) + 2))
                spans.append((start, scheme))
                break
            start = haystack.find(f" {alias} ", start + 1)
    ordered: list[SchemeId] = []
    for _, scheme in sorted(spans):
        if scheme not in ordered:
            ordered.append(scheme)
    return ordered


def mentions_out_of_corpus_scheme(text: str) -> bool:
    """Whether the question names a fund house or scheme this corpus does not cover."""
    haystack = normalise(text)
    return any(re.search(rf"\b{re.escape(marker)}\b", haystack) for marker in OUT_OF_CORPUS_MARKERS)


def detect_fact_types(text: str) -> list[FactType]:
    """Return the fact types asked about, ordered by where they appear in the text."""
    haystack = normalise(text)
    found: list[tuple[int, FactType]] = []
    for fact_type, pattern in FACT_KEYWORDS:
        match = re.search(pattern, haystack)
        if match:
            found.append((match.start(), fact_type))
    ordered: list[FactType] = []
    for _, fact_type in sorted(found):
        if fact_type not in ordered:
            ordered.append(fact_type)
    for general, specific in FACT_SPECIALISATIONS.items():
        if general in ordered and specific in ordered:
            ordered.remove(specific)
            ordered.insert(ordered.index(general), specific)
    return ordered


def detect_plan(text: str) -> Plan | None:
    """Return the plan named, or None when the question does not say.

    None is a real answer here, not a failure: the corpus keeps direct and regular on
    separate pages with different numbers, so an unspecified plan is a question the
    app asks back rather than resolves.
    """
    haystack = normalise(text)
    hits = [plan for plan, pattern in PLAN_KEYWORDS if re.search(pattern, haystack)]
    return hits[0] if len(hits) == 1 else None
