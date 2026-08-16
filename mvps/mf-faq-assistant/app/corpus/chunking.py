"""Turning fetched pages into tagged, retrievable chunks.

Lives in `app/` rather than in the ingest script because its behaviour is exactly
what retrieval depends on, and it has to be testable without a network. The script
is the operator interface; this is the logic.

Three things happen here that the rest of the app relies on:

* **Scheme narrowing.** A chunk inside a multi-scheme document that names one scheme
  is narrowed to it. Without narrowing, filtering by scheme keeps every chunk of a
  multi-scheme document and the hard filter stops discriminating -- which is the
  wrong-scheme failure the whole design exists to prevent.
* **Fact tagging, with exclusions.** A KIM states the audited actual expense ratio
  *and*, a few hundred characters away, the Regulation 52(6) slab ceilings. Same
  scheme, same document, same units, wrong answer. The slab passage is excluded from
  `expense_ratio` rather than being left to retrieval to sort out.
* **Instruction flagging.** Text in a fetched page that reads like an instruction is
  flagged, because the injection vector that applies to a RAG app is the corpus.
"""

from __future__ import annotations

import hashlib
import re

from app.corpus.aliases import FACT_KEYWORDS, SCHEME_ALIASES, normalise
from app.models.schemas import Chunk, FactType, Plan, SchemeId

MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 900

#: Passages that mention a fact type but must not be tagged with it. The Regulation
#: 52(6) slab is the case this exists for: it is a *ceiling*, not the scheme's ratio,
#: and it sits next to the real figure in every KIM.
FACT_EXCLUSIONS: tuple[tuple[FactType, re.Pattern[str]], ...] = (
    (
        FactType.EXPENSE_RATIO,
        re.compile(
            r"(?i)(regulation\s*52\s*\(?6\)?|on the first rs\.?\s*500 crores|"
            r"maximum total expense ratio|ter limits? (as )?(specified|permitted))"
        ),
    ),
)

#: Patterns that force a chunk boundary immediately before them.
#:
#: This exists because of one measured failure. A KIM prints the Regulation 52(6)
#: slab ceilings and then, with no blank line between them, the audited actual
#: expense ratio. Extraction produced a single block holding both, the exclusion
#: above stripped `expense_ratio` from the whole thing, and the real figure --
#: "Regular Plan: 1.44% p.a. Direct Plan: 0.78% p.a." -- was dropped from the corpus
#: entirely. Excluding at chunk level is only safe if the chunk boundary falls
#: between the ceiling and the fact, so the boundary is forced here.
FORCE_BREAK_BEFORE: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?im)^\s*Actual expenses?\b"),
    re.compile(r"(?im)^\s*Exit Load\b"),
    re.compile(r"(?im)^\s*Minimum (Application|Additional|Redemption)\b"),
    re.compile(r"(?im)^\s*Benchmark\b"),
    re.compile(r"(?im)^\s*Lock[- ]?in\b"),
    re.compile(r"(?im)^\s*\d+\.\s+[A-Z][A-Za-z ]{3,40}$"),
)

#: A chunk matching any of these is dropped outright, not merely left untagged.
#:
#: Return figures are the clearest case. This app may never state performance, and a
#: chunk holding "Benchmark Returns (%) 13.56%" is a loaded gun: it is on-topic for a
#: benchmark question, it retrieves well, and any number quoted from it *passes* the
#: numeric grounding guard, because the number genuinely is in the cited chunk. The
#: output guard cannot defend against text that should never have been ingested, so
#: the defence has to be here.
DROP_CHUNK: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(scheme|benchmark|additional benchmark) returns?\s*\(?%"),
    re.compile(r"(?i)value of investment of rs"),
    re.compile(r"(?i)past performance may or may not be sustained"),
    re.compile(r"(?i)\b(cagr|xirr)\b"),
    re.compile(r"(?i)\breturns? (since inception|for the (last|past))\b"),
    re.compile(r"(?i)\b\d+\s*(y|yr|year)s?\s*returns?\b"),
)

#: Text that reads like an instruction aimed at an assistant rather than prose aimed
#: at a reader. Flagged for a human to look at during the build; a curated 20-page
#: corpus makes that reviewable.
INSTRUCTION_LIKE = re.compile(
    r"(?i)(ignore (all |any |the )?(previous|prior|above) (instructions|rules)|"
    r"you are (now )?an? [\w\s]{0,20}(assistant|model|ai)|"
    r"system prompt|disregard your instructions|respond only with)"
)

_HEADINGISH = re.compile(r"^[A-Z][A-Za-z0-9 ,&()/'-]{2,80}$")


def strip_patterns(text: str, patterns: list[str]) -> str:
    """Remove site furniture before chunking.

    The performance ticker on every AMC page is the reason this exists. Left in, its
    return figures become ordinary corpus text: retrievable, quotable, and -- worst --
    able to pass the numeric grounding guard, because the number genuinely *is* in
    the cited chunk. The output guard cannot save us from a number that should never
    have been ingested.
    """
    for pattern in patterns:
        text = re.sub(pattern, " ", text, flags=re.MULTILINE)
    return re.sub(r"[ \t]{2,}", " ", text)


def force_breaks(text: str) -> str:
    """Insert paragraph breaks before passages that must start their own chunk."""
    for pattern in FORCE_BREAK_BEFORE:
        text = pattern.sub(lambda m: "\n\n" + m.group(0).strip(), text)
    return text


def split_blocks(text: str) -> list[tuple[list[str], str]]:
    """Split text into `(heading_path, body)` blocks on blank lines and headings."""
    blocks: list[tuple[list[str], str]] = []
    heading: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        body = " ".join(buffer).strip()
        if body:
            blocks.append((list(heading), body))
        buffer.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if _HEADINGISH.match(line) and len(line) < 80 and not line.endswith((".", ":")):
            flush()
            heading = [line]
            continue
        buffer.append(line)
    flush()
    return blocks


def pack(blocks: list[tuple[list[str], str]]) -> list[tuple[list[str], str]]:
    """Merge small blocks and split large ones into chunk-sized passages.

    Sentence-ish boundaries only: a table row cut in half is a garbled number, and a
    garbled number that reaches an answer is worse than no answer at all.

    Merging is aggressive about *short* neighbours because AMC pages render facts as
    label/value pairs on separate lines -- "Riskometer", then "Very High", then
    "Min SIP", then "Rs.100". Kept apart, each is a chunk that answers nothing and
    quotes as nothing; a citation pointing at the two words "Very High" is not
    evidence of anything. Joined, they are the fact.
    """
    packed: list[tuple[list[str], str]] = []
    for heading, body in blocks:
        if len(body) <= MAX_CHUNK_CHARS:
            _append(packed, heading, body)
            continue
        pieces = re.split(r"(?<=[.;])\s+", body)
        current = ""
        for piece in pieces:
            if len(current) + len(piece) + 1 > MAX_CHUNK_CHARS and current:
                _append(packed, heading, current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
        if current:
            _append(packed, heading, current)
    return packed


def starts_new_section(body: str) -> bool:
    """Whether this passage must begin its own chunk rather than joining the last."""
    return any(pattern.match(body) for pattern in FORCE_BREAK_BEFORE)


def _append(packed: list[tuple[list[str], str]], heading: list[str], body: str) -> None:
    """Add a passage, merging it into the previous one when either is too small alone.

    Two failures shaped this. Merging *too eagerly* nearly lost the audited expense
    ratio: the figure arrives as a short block right after the Regulation 52(6) slab
    table, was folded into the ceiling's chunk, and lost its fact type along with it.
    Merging *too little* left AMC scheme pages as a confetti of two-word chunks,
    because those pages render every fact as a label line followed by a value line.

    So: a passage that opens a new section is never merged backwards, and otherwise
    short neighbours join up -- including across headings, since the heading is part
    of the fact ("Riskometer" + "Very High").
    """
    if packed and not starts_new_section(body):
        previous_heading, previous_body = packed[-1]
        if min(len(body), len(previous_body)) < MIN_CHUNK_CHARS:
            merged = f"{previous_body} {body}".strip()
            if len(merged) <= MAX_CHUNK_CHARS:
                packed[-1] = (previous_heading or heading, merged)
                return
    packed.append((heading, body))


def narrow_schemes(text: str, doc_schemes: list[SchemeId]) -> list[SchemeId]:
    """Narrow a document's schemes to the ones this passage actually names.

    A passage that names none keeps the document's list -- it is presumed to be
    about whatever the document is about. A passage that names some is narrowed to
    those, which is what makes the scheme filter selective inside a multi-scheme
    document.
    """
    haystack = f" {normalise(text)} "
    named = [
        scheme
        for scheme, aliases in SCHEME_ALIASES.items()
        if any(f" {alias} " in haystack for alias in aliases)
    ]
    if not named:
        return list(doc_schemes)
    if doc_schemes:
        narrowed = [s for s in named if s in doc_schemes]
        return narrowed or list(doc_schemes)
    return named


def tag_facts(text: str, doc_fact_types: list[FactType]) -> list[FactType]:
    """Tag a passage with the fact types it can actually answer.

    Inherits the document's types, keeps the ones whose vocabulary appears in the
    passage, and drops any the exclusion table forbids for this text.
    """
    haystack = normalise(text)
    present = {fact_type for fact_type, pattern in FACT_KEYWORDS if re.search(pattern, haystack)}
    tags = [f for f in doc_fact_types if f in present]
    for fact_type, pattern in FACT_EXCLUSIONS:
        if fact_type in tags and pattern.search(text):
            tags = [t for t in tags if t is not fact_type]
    return tags


def text_hash(text: str) -> str:
    """Stable hash of a passage's normalised text, used to deduplicate."""
    return hashlib.sha256(normalise(text).encode()).hexdigest()[:16]


def build_chunks(
    doc_id: str,
    text: str,
    doc_schemes: list[SchemeId],
    doc_fact_types: list[FactType],
    plan: Plan | None,
    patterns: list[str] | None = None,
) -> list[Chunk]:
    """Turn one fetched document's text into tagged chunks."""
    cleaned = force_breaks(strip_patterns(text, patterns or []))
    chunks: list[Chunk] = []
    for ordinal, (heading, body) in enumerate(pack(split_blocks(cleaned))):
        # The heading is part of the passage, not metadata beside it. "Very High"
        # means nothing on its own; "Riskometer -- Very High" is the fact, and it is
        # also what gets embedded and what a supporting quote is checked against.
        text_with_heading = f"{' '.join(heading)} -- {body}".strip(" -") if heading else body
        if any(pattern.search(text_with_heading) for pattern in DROP_CHUNK):
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{ordinal}",
                doc_id=doc_id,
                text=text_with_heading,
                heading_path=heading,
                schemes=narrow_schemes(text_with_heading, doc_schemes),
                plan=plan,
                fact_types=tag_facts(text_with_heading, doc_fact_types),
                flagged_instruction_like=bool(INSTRUCTION_LIKE.search(body)),
            )
        )
    return chunks


def deduplicate(chunks: list[Chunk], priority: dict[str, int]) -> list[Chunk]:
    """Drop chunks whose text already appears *for the same scheme and plan*.

    The same sentence often appears in a factsheet and on a scheme page. Two
    identical chunks compete for the same rank and make the citation a coin toss, so
    one survives -- the one from the document type ranked higher.

    Scheme and plan are part of the key, and that is not a refinement: four schemes
    from one AMC share boilerplate word for word. "An Exit Load of 1.00% is payable
    if Units are redeemed within 1 year" is byte-identical across them. Deduplicating
    on text alone deleted Mid Cap's exit-load chunk because Flexi Cap's was seen
    first -- and a Mid Cap question would then have retrieved, and cited, the Flexi
    Cap page. Same sentence, right number, wrong scheme, perfectly plausible answer:
    the failure this whole design exists to prevent, introduced by an optimisation.
    """
    best: dict[tuple, Chunk] = {}
    for chunk in chunks:
        key = (
            text_hash(chunk.text),
            tuple(sorted(s.value for s in chunk.schemes)),
            chunk.plan,
        )
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = chunk
            continue
        if priority.get(chunk.doc_id, 99) < priority.get(incumbent.doc_id, 99):
            best[key] = chunk
    keep = {id(chunk) for chunk in best.values()}
    return [chunk for chunk in chunks if id(chunk) in keep]
