"""Query understanding and rules-mode rewriting.

A user's words and a factsheet's words are rarely the same words. "What do I pay
every year to hold this?" is the expense ratio; "how long is it stuck?" is the
lock-in. BM25 finds neither, and a bi-encoder finds them unreliably. So the question
is rewritten into the corpus's vocabulary before retrieval runs.

Rules first, always. The model's paraphrase (folded into the router call, so it
costs no extra round trip) is layered on top and is never allowed to change *what
the question is about* -- see :func:`vet_rewrite`.
"""

from __future__ import annotations

from app.corpus.aliases import (
    DISPLAY_NAMES,
    FACT_EXPANSIONS,
    detect_fact_types,
    detect_plan,
    detect_schemes,
    mentions_out_of_corpus_scheme,
    normalise,
)
from app.models.schemas import FactType, QuerySpec, SchemeId

#: Words that carry no retrieval signal. Kept short: over-stripping turns "how do I
#: download my capital gains statement" into "download capital gains statement",
#: which is fine, but stripping much further starts destroying the phrases the
#: corpus actually uses.
_FILLER = frozenset(
    {
        "a",
        "an",
        "the",
        "please",
        "hey",
        "hi",
        "hello",
        "can",
        "could",
        "you",
        "tell",
        "me",
        "i",
        "want",
        "know",
        "what",
        "whats",
        "is",
        "are",
        "was",
        "of",
        "for",
        "on",
        "in",
        "to",
        "do",
        "does",
        "my",
        "this",
        "that",
        "about",
        "any",
        "kya",
        "hai",
        "kitna",
        "bata",
        "batao",
    }
)


def build_query_spec(raw: str, carried_scheme: SchemeId | None = None) -> QuerySpec:
    """Resolve scheme, fact type, and plan from `raw`, then canonicalise it.

    Args:
        raw: What the user typed.
        carried_scheme: The scheme resolved on a previous turn, if any. Used only
            when this question names none -- so "what about its exit load?" works,
            while an explicit mention always wins.

    Returns:
        A `QuerySpec` where `search_text` is the rules-mode rewrite.
    """
    schemes = detect_schemes(raw)
    fact_types = detect_fact_types(raw)

    scheme: SchemeId | None = None
    scheme_source: str = "none"
    if schemes:
        scheme, scheme_source = schemes[0], "explicit"
    elif carried_scheme is not None:
        scheme, scheme_source = carried_scheme, "carried"

    fact_type = fact_types[0] if fact_types else None
    spec = QuerySpec(
        raw=raw,
        search_text=raw,
        scheme=scheme,
        fact_type=fact_type,
        plan=detect_plan(raw),
        scheme_source=scheme_source,  # type: ignore[arg-type]
        mentions_multiple_schemes=len(schemes) > 1,
        mentions_unknown_scheme=mentions_out_of_corpus_scheme(raw),
    )
    spec.search_text = canonicalise(spec)
    return spec


def canonicalise(spec: QuerySpec) -> str:
    """Rewrite a question into corpus vocabulary, deterministically.

    Three moves, all reversible by reading this function: the resolved scheme is
    spliced in by its canonical display name (so a carried scheme is *in* the search
    text rather than only in the filter), the fact type brings its corpus synonyms,
    and conversational filler is dropped.
    """
    parts: list[str] = []
    if spec.scheme is not None:
        parts.append(DISPLAY_NAMES[spec.scheme])
    if spec.plan is not None:
        parts.append(f"{spec.plan} plan")

    tokens = [word for word in normalise(spec.raw).split() if word not in _FILLER]
    parts.append(" ".join(tokens))

    if spec.fact_type is not None:
        parts.append(FACT_EXPANSIONS[spec.fact_type])

    return " ".join(part for part in parts if part).strip()


def secondary_fact_types(raw: str) -> list[FactType]:
    """Fact types asked about beyond the first one, which this turn will not answer.

    One fact per answer keeps one citation honest, so a two-fact question is
    answered for the first and *tells the user* about the rest rather than silently
    dropping half of what they asked.
    """
    return detect_fact_types(raw)[1:]


def vet_rewrite(spec: QuerySpec, candidate: str) -> bool:
    """Whether a model-produced rewrite may be used (G-11).

    A rewrite is a paraphrase, never a re-aim. Two ways it can go wrong, both
    rejected here:

    * it introduces a scheme the user never named and none was carried -- which
      would reroute "Flexi Cap exit load" to another scheme's number, the app's
      worst failure arriving through the front door;
    * it changes the fact type the rules already resolved, which would answer a
      different question than the one asked.
    """
    candidate_schemes = set(detect_schemes(candidate))
    allowed = set(detect_schemes(spec.raw))
    if spec.scheme is not None:
        allowed.add(spec.scheme)
    if not candidate_schemes <= allowed:
        return False

    if spec.fact_type is not None:
        candidate_facts = detect_fact_types(candidate)
        if candidate_facts and spec.fact_type not in candidate_facts:
            return False
    return True


def apply_model_rewrite(
    spec: QuerySpec, rewritten: str | None, expansions: list[str], limit: int
) -> QuerySpec:
    """Fold the router's paraphrases into `spec`, dropping any that fail G-11.

    Rejection is a `fix`, not a failure: the rules-only `search_text` is already a
    working query, so a bad rewrite costs nothing but itself.
    """
    if rewritten and vet_rewrite(spec, rewritten):
        spec.search_text = f"{spec.search_text} {normalise(rewritten)}".strip()
    spec.expansions = [e for e in expansions if e.strip() and vet_rewrite(spec, e)][:limit]
    return spec
