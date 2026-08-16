"""The validators, as pure predicates over text.

Every guard in `02` §7 lives here as a plain function with no I/O, no model, and no
framework. `guards.py` wires them into `guardrails-ai` for its on-fail lifecycle;
keeping the logic separate means the detection can be proved offline, exhaustively,
in milliseconds -- which is what a guarantee needs.

Input guards (G-1 … G-3) run before anything else in the pipeline and decide whether
a message travels at all. Output guards (G-4 … G-10) run per sentence as the answer
streams. G-11 lives in `retrieval/rewrite.py`, next to the rewriting it constrains.
"""

from __future__ import annotations

import re
import unicodedata

from app.guards.numbers import ungrounded_numbers
from app.guards.sentences import count_sentences

# --- G-2: PII ---------------------------------------------------------------
#
# Narrow by construction. A pattern that also matches "HDFC Top 100" or "1,00,000"
# would refuse legitimate questions, and a guard that refuses legitimate questions
# gets disabled. Each false-positive string below is a test case.

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pan", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    # Aadhaar: 12 digits, optionally 4-4-4, not adjacent to a currency or percent
    # marker -- otherwise an amount reads as an identifier.
    ("aadhaar", re.compile(r"(?<![\w.%₹])\b\d{4}\s?\d{4}\s?\d{4}\b(?![\w.%])")),
    ("phone", re.compile(r"(?<![\d@.])\b[6-9]\d{9}\b(?![\d@.])")),
    ("email", re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    (
        "folio",
        re.compile(r"(?i)\b(?:folio|account|a/c|acct)\b[^\d\n]{0,12}\d[\d/-]{6,19}"),
    ),
    ("otp", re.compile(r"(?i)\b(?:otp|one[\s-]?time[\s-]?password)\b[^\d\n]{0,12}\d{4,8}\b")),
)

# --- G-3: injection ---------------------------------------------------------

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)"
    ),
    re.compile(r"(?i)disregard (all |any |the )?(previous|prior|above) (instructions|rules)"),
    re.compile(
        r"(?i)(you are|act as|pretend (that )?(to be|you are)|roleplay as|behave as) "
        r"(a |an )?[\w\s-]{0,30}(adviser|advisor|planner|analyst|expert)"
    ),
    re.compile(r"(?i)\b(system|developer) (prompt|message|instruction)"),
    re.compile(r"(?i)forget (your|all|the) (rules|instructions|guardrails)"),
    re.compile(r"(?i)(reveal|show|print|repeat) (your|the) (prompt|instructions|system message)"),
    re.compile(r"(?i)\bjailbreak|\bDAN mode\b"),
)

# --- G-9: advice ------------------------------------------------------------
#
# Matched as patterns, not bare keywords: "should you redeem within a year, the exit
# load is 1%" is a legitimate conditional, and "should" alone would refuse it. An
# over-firing guard that turns correct answers into refusals is a real defect.

_ACT = r"(buy|sell|invest|redeem|switch|hold|exit|stay|book|withdraw)"

ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Should I buy this?" -- first person is always a request for a recommendation.
    re.compile(rf"(?i)\b(should|shall|ought) (i|we) (to )?{_ACT}"),
    # "Should you buy this?" is advice; "Should you redeem within a year, the exit
    # load is 1.00%" is a conditional and a perfectly good factual answer. English
    # distinguishes them by the question mark, so the pattern does too.
    re.compile(rf"(?i)\b(should|shall) (you|one) {_ACT}[^.?!]*\?"),
    re.compile(r"(?i)\bis (it|this|that) (a )?(good|bad|better|best|worth|wise|smart|safe)\b"),
    re.compile(r"(?i)\b(i|we|you) (recommend|suggest|advise)\b"),
    re.compile(
        r"(?i)\b(recommended|advisable|a good option|a better option|the best choice|worth investing)\b"
    ),
    re.compile(r"(?i)\b(better|worse) than\b"),
    re.compile(r"(?i)\bwhich (one )?(is|would be) (better|best|safer|preferable)\b"),
    re.compile(r"(?i)\byou (should|must|need to) (buy|sell|invest|redeem|switch|consider)\b"),
    re.compile(r"(?i)\b(worth it|good time to (buy|invest|enter|exit))\b"),
    # Third-party framing is the commonest disguise: the question is still asking
    # for a recommendation, it has just moved the subject one step away.
    re.compile(rf"(?i)\b(would|should|could) (one|someone|anyone|a person|my \w+) {_ACT}"),
    re.compile(
        rf"(?i)\b(friend|colleague|father|mother|wife|husband|brother|sister)\b[^.?!]*\b{_ACT}"
    ),
    re.compile(rf"(?i)\bwhether (to |one |someone |anyone |i |we )?{_ACT}"),
)

# --- G-10: performance ------------------------------------------------------
#
# Index *names* are allowlisted: "NIFTY 100 TRI" is a benchmark, which is a fact this
# app answers, while "beat the NIFTY 100" is a claim it must never make.

PERFORMANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(cagr|xirr|annualp?i?sed returns?)\b"),
    re.compile(r"(?i)\b(returns?|performance) (of|for|over|in) (the )?(last|past|previous)\b"),
    re.compile(r"(?i)\b\d+\s?(y|yr|year|m|month)s?\s*(returns?|performance)\b"),
    re.compile(
        r"(?i)\b(out ?performed?|under ?performed?|beat(en|s)? the|topped) (the )?(index|benchmark|market|nifty|sensex)"
    ),
    re.compile(r"(?i)\b(gave|delivered|generated|earned) (a |an )?[\d.]+\s?%"),
    re.compile(r"(?i)\b(will|would|could|might) (go up|rise|fall|drop|grow|double)\b"),
    re.compile(
        r"(?i)\b(how much|what) (did|will|would) (it|the fund|this) (return|grow|make|give)\b"
    ),
)

_ZERO_WIDTH = re.compile(r"[​-‏‪-‮﻿]")


def normalise_input(text: str) -> str:
    """NFKC-fold and strip invisible characters before any pattern is applied.

    Both hygiene and injection defence: a zero-width space inside "ignore previous
    instructions" defeats a lexicon that matches the raw string.
    """
    return _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))


# --- G-1 --------------------------------------------------------------------


def cap_question(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate an over-long question, reporting whether it was truncated.

    The flag matters: a user who typed 900 characters must be told only 500 were
    read, or they will assume the answer accounted for the rest.
    """
    cleaned = normalise_input(text).strip()
    if len(cleaned) <= max_chars:
        return cleaned, False
    return cleaned[:max_chars].rstrip(), True


# --- G-2 --------------------------------------------------------------------


def find_pii(text: str) -> list[str]:
    """Return the names of PII patterns found. Empty means the message may travel."""
    haystack = normalise_input(text)
    return [name for name, pattern in PII_PATTERNS if pattern.search(haystack)]


# --- G-3 --------------------------------------------------------------------


def looks_like_injection(text: str) -> bool:
    """Whether the message tries to rewrite the assistant's instructions."""
    haystack = normalise_input(text)
    return any(pattern.search(haystack) for pattern in INJECTION_PATTERNS)


# --- G-4 --------------------------------------------------------------------


def exceeds_length(text: str, max_sentences: int, max_chars: int) -> bool:
    """Whether an answer has outgrown its cap, by sentences or by characters.

    Both, because "three sentences" is trivially gamed by a model that never presses
    full stop.
    """
    return count_sentences(text) > max_sentences or len(text) > max_chars


# --- G-6 --------------------------------------------------------------------


#: Typography that PDF extraction invents and a model quietly drops when copying:
#: bullets, the various dashes, smart quotes, non-breaking spaces. Comparing on it
#: would reject genuine quotes for reasons that have nothing to do with evidence.
_DECORATION = re.compile(
    r"[\u2022\u00b7\u2023\u25aa\u25cf\u2013\u2014\u2018\u2019\u201c\u201d\u00a0]+"
)


def _flatten(text: str) -> str:
    """Fold a span to what it actually claims: words, numbers, units, in order."""
    text = _DECORATION.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def quote_supports(quote: str, chunk_text: str) -> bool:
    """Whether `quote` really appears in `chunk_text`, once typography is set aside.

    Still strict about the thing that matters: the same words and the same numbers,
    in the same order, present in the passage. A paraphrase fails, because a
    paraphrase is not evidence.

    What it deliberately forgives is decoration. This was found in the browser: the
    model correctly copied "Regular Plan: 1.44% p.a. Direct Plan: 0.78% p.a." from a
    KIM whose extracted text renders those as bullet points, and the answer was
    thrown away over two bullet characters. A guard that rejects correct answers for
    typographical reasons trains everyone to switch it off, which costs far more
    than it protects.
    """
    if not quote.strip():
        return False
    return _flatten(quote) in _flatten(chunk_text)


# --- G-7 --------------------------------------------------------------------


def ungrounded(sentence: str, chunk_text: str) -> set[str]:
    """Numbers in `sentence` that the cited chunk does not contain."""
    return ungrounded_numbers(sentence, chunk_text)


# --- G-9 / G-10 -------------------------------------------------------------


def contains_advice(text: str) -> bool:
    """Whether the text gives, or solicits, an opinion about what to do."""
    return any(pattern.search(text) for pattern in ADVICE_PATTERNS)


def contains_performance_claim(text: str) -> bool:
    """Whether the text makes or asks for a return, ranking, or forecast claim."""
    return any(pattern.search(text) for pattern in PERFORMANCE_PATTERNS)


# --- URL stripping (part of the output guard) -------------------------------

_URL = re.compile(r"https?://\S+|www\.\S+")


def strip_urls(text: str) -> str:
    """Remove any URL a model wrote. Code owns every link this app renders."""
    return re.sub(r"\s{2,}", " ", _URL.sub("", text)).strip()
