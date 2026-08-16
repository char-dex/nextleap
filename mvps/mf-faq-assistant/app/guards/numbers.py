"""Number extraction and normalisation for the grounding check (G-7).

G-7 is the cheapest strong defence against this app's worst failure: a plausible
expense ratio that no source states. Every number in an answer must appear in the
cited chunk -- and a hallucinated number, by definition, does not.

The normalisation is the load-bearing part. `1.50%` and `1.5%` are the same number,
`Rs. 5,000` and `5000` are the same number, and `1,00,000` is Indian grouping for
one hundred thousand. Without that, G-7 rejects correct answers, and a validator
that rejects correct answers is a validator someone switches off -- at which point
it protects nothing at all.
"""

from __future__ import annotations

import re

#: Word-numbers up to twelve. "three years" and "3 years" are the same lock-in.
WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

#: Indian scale words, which appear in AMC documents far more often than they do in
#: an answer -- but "Rs.500 crores" in a chunk has to match "500 crore" in a quote.
SCALE_WORDS: dict[str, int] = {
    "lakh": 100_000,
    "lakhs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

_NUMBER = re.compile(
    r"""
    (?P<scaled>\d[\d,]*(?:\.\d+)?)\s*(?P<scale>lakhs?|crores?)\b   # 500 crores
    |
    (?P<plain>\d[\d,]*(?:\.\d+)?)                                   # 1,00,000 / 1.50
    """,
    re.VERBOSE | re.IGNORECASE,
)

_WORD_NUMBER = re.compile(
    r"\b(" + "|".join(WORD_NUMBERS) + r")\b(?:\s+(lakhs?|crores?))?", re.IGNORECASE
)


def _canonical(value: str, scale: str | None = None) -> str:
    """Return a comparable form: no grouping, no trailing zeros, scale applied."""
    number = float(value.replace(",", ""))
    if scale:
        number *= SCALE_WORDS[scale.lower()]
    if number == int(number):
        return str(int(number))
    return f"{number:.10g}"


def extract_numbers(text: str) -> set[str]:
    """Return every number in `text`, in canonical form.

    Digits, Indian and Western grouping, decimals, scale words, and word-numbers all
    collapse to the same representation, so equality means "the same number" rather
    than "the same characters".
    """
    found: set[str] = set()
    for match in _NUMBER.finditer(text):
        if match.group("scaled"):
            found.add(_canonical(match.group("scaled"), match.group("scale")))
        else:
            found.add(_canonical(match.group("plain")))
    for match in _WORD_NUMBER.finditer(text):
        word, scale = match.group(1).lower(), match.group(2)
        found.add(_canonical(WORD_NUMBERS[word], scale))
    return found


def ungrounded_numbers(answer: str, source: str) -> set[str]:
    """Numbers stated in `answer` that do not appear in `source`.

    An empty result is the pass condition for G-7. An answer with no numbers at all
    passes trivially, which is correct: "there is no exit load on this scheme" is a
    complete, grounded answer that happens to contain no figures.
    """
    return extract_numbers(answer) - extract_numbers(source)
