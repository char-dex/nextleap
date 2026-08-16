"""Sentence boundaries, so a stream can be guarded one sentence at a time.

Streaming and "nothing unverified reaches the screen" are reconciled by never
treating a partial sentence as releasable output: tokens accumulate in a buffer, and
a sentence is only flushed once it is complete *and* has passed every guard.

That makes boundary detection load-bearing rather than cosmetic. A false boundary
releases a fragment the guards judged out of context; a missed boundary means the
buffer never flushes and the answer never appears. Financial text is full of traps
for a naive `split(".")`: `Rs.100`, `1.00%`, `p.a.`, `i.e.`, `No.`, `Ltd.`
"""

from __future__ import annotations

import re

#: Abbreviations whose full stop never ends a sentence. Lower-cased for comparison.
ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "rs",
        "p.a",
        "pa",
        "i.e",
        "e.g",
        "no",
        "ltd",
        "pvt",
        "inc",
        "co",
        "vs",
        "approx",
        "etc",
        "mr",
        "ms",
        "dr",
        "sr",
        "jr",
        "st",
        "fig",
        "sec",
        "reg",
        "cir",
        "amc",
        "nav",
        "sip",
        "ter",
        "elss",
        "sid",
        "kim",
        "u/s",
    }
)

_TERMINATOR = re.compile(r"[.!?]")
_TRAILING_WORD = re.compile(r"([A-Za-z][A-Za-z./]*)$")


def _is_boundary(text: str, index: int) -> bool:
    """Whether the terminator at `index` really ends a sentence."""
    char = text[index]
    before = text[:index]
    after = text[index + 1 :]

    if char == ".":
        # A decimal point: digit on both sides. "1.00%", "Rs.100", "0.78% p.a."
        if before[-1:].isdigit() and after[:1].isdigit():
            return False
        # An abbreviation: the word ending at this dot is a known one.
        word = _TRAILING_WORD.search(before)
        if word and word.group(1).rstrip(".").lower() in ABBREVIATIONS:
            return False
        # A single initial, "A. Ganatra" -- one standalone capital letter, not the
        # tail of a token like "80C" (which does end a sentence).
        if re.search(r"(?:^|\s)[A-Z]$", before):
            return False

    # A terminator with nothing after it yet may still be mid-token in a stream, but
    # the caller decides that by passing `final`; here, end of text is a boundary.
    if not after:
        return True
    # Otherwise require whitespace or a closing bracket/quote then whitespace.
    return bool(re.match(r'^["\')\]]?\s', after))


def split_sentences(text: str) -> list[str]:
    """Split `text` into sentences, respecting decimals and abbreviations."""
    sentences: list[str] = []
    start = 0
    for match in _TERMINATOR.finditer(text):
        index = match.start()
        if _is_boundary(text, index):
            sentence = text[start : index + 1].strip()
            if sentence:
                sentences.append(sentence)
            start = index + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def take_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split a streaming buffer into finished sentences and the unfinished remainder.

    Args:
        buffer: Everything received so far and not yet flushed.

    Returns:
        `(complete, remainder)`. `complete` is safe to validate and release;
        `remainder` stays in the buffer, because a validator that runs on half a
        sentence is not a validator.
    """
    complete: list[str] = []
    start = 0
    for match in _TERMINATOR.finditer(buffer):
        index = match.start()
        # A terminator at the very end of the buffer is ambiguous mid-stream: the
        # next token may be a digit, turning "1." into "1.5". Leave it buffered.
        if index == len(buffer) - 1:
            continue
        if _is_boundary(buffer, index):
            sentence = buffer[start : index + 1].strip()
            if sentence:
                complete.append(sentence)
            start = index + 1
    return complete, buffer[start:]


def count_sentences(text: str) -> int:
    """How many sentences `text` contains."""
    return len(split_sentences(text))
