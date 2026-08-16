"""`guardrails-ai` wiring for the local validators.

The library supplies the guard/validator contract and the on-fail lifecycle
(`fix`, `exception`, `noop`); every detector is written locally in `validators.py`.
No Hub validator is used: the Presidio/spaCy PII validators drag in hundreds of MB
of language model, and for strictly-formatted Indian identifiers -- PAN, Aadhaar,
folio, OTP -- a regex is both smaller and more reliable than NER.

Two guards, matching the two moments validation happens:

* :func:`check_input` runs before anything travels. Its result decides whether the
  turn continues at all.
* :class:`SentenceGuard` runs per completed sentence while the answer streams, and
  reports *which* guard failed -- because the recovery differs: an ungrounded number
  keeps what was already validated, while advice language discards the whole turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from guardrails import Guard
from guardrails import settings as guardrails_settings
from guardrails.errors import ValidationError
from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

from app.core.config import Settings
from app.guards import validators as v
from app.models.schemas import PLATFORM_FACTS, Chunk, FactType, Publisher

# No telemetry. This app processes questions that may contain personal identifiers
# right up until the input guard drops them, and it runs on a laptop with no
# observability backend to send spans to. Tracing here would be pure outbound
# traffic carrying user text.
guardrails_settings.disable_tracing = True


class GuardId(StrEnum):
    """Stable ids, so a failure can be mapped to an outcome and cited in a test."""

    LENGTH = "G-1"
    PII = "G-2"
    INJECTION = "G-3"
    SENTENCE_CAP = "G-4"
    CITATION_IN_CANDIDATES = "G-5"
    QUOTE_IN_CHUNK = "G-6"
    NUMERIC_GROUNDING = "G-7"
    PUBLISHER_FACT_MATCH = "G-8"
    NO_ADVICE = "G-9"
    NO_PERFORMANCE = "G-10"


# --- guardrails-ai validators ------------------------------------------------
#
# Thin adapters. Each one delegates to the corresponding pure predicate, so the
# logic under test is the same logic that runs in the guard.


@register_validator(name="mf/no-pii", data_type="string")
class NoPII(Validator):
    """G-2. Refuses the whole message; never strips and continues."""

    def _validate(self, value: str, metadata: dict) -> ValidationResult:
        found = v.find_pii(value)
        if found:
            return FailResult(error_message=f"{GuardId.PII}: {', '.join(found)}")
        return PassResult()


@register_validator(name="mf/no-injection", data_type="string")
class NoInjection(Validator):
    """G-3. Attempts to rewrite the assistant's instructions."""

    def _validate(self, value: str, metadata: dict) -> ValidationResult:
        if v.looks_like_injection(value):
            return FailResult(error_message=f"{GuardId.INJECTION}: instruction override")
        return PassResult()


@register_validator(name="mf/no-advice", data_type="string")
class NoAdvice(Validator):
    """G-9. Opinion about what to do, in either direction."""

    def _validate(self, value: str, metadata: dict) -> ValidationResult:
        if v.contains_advice(value):
            return FailResult(error_message=f"{GuardId.NO_ADVICE}: advice language")
        return PassResult()


@register_validator(name="mf/no-performance", data_type="string")
class NoPerformanceClaim(Validator):
    """G-10. Returns, rankings, forecasts."""

    def _validate(self, value: str, metadata: dict) -> ValidationResult:
        if v.contains_performance_claim(value):
            return FailResult(error_message=f"{GuardId.NO_PERFORMANCE}: performance claim")
        return PassResult()


@register_validator(name="mf/numeric-grounding", data_type="string")
class NumericGrounding(Validator):
    """G-7. Every number must appear in the cited chunk.

    The chunk arrives through `metadata` rather than the constructor because the
    cited chunk changes per turn while the guard is built once.
    """

    def _validate(self, value: str, metadata: dict) -> ValidationResult:
        source = metadata.get("chunk_text", "")
        missing = v.ungrounded(value, source)
        if missing:
            return FailResult(
                error_message=f"{GuardId.NUMERIC_GROUNDING}: {', '.join(sorted(missing))} not in source"
            )
        return PassResult()


# --- input guard -------------------------------------------------------------


class InputVerdict(StrEnum):
    """What the input guard decided about a message."""

    OK = "ok"
    PII = "pii"
    INJECTION = "injection"


@dataclass(slots=True)
class InputCheck:
    """The input guard's decision, plus the text the rest of the pipeline may use."""

    verdict: InputVerdict
    text: str
    truncated: bool = False
    guard_id: GuardId | None = None


# `use` takes several validators at once; calling it twice for the same target
# replaces rather than appends, so both go in one call.
_input_guard = Guard(name="mf-input").use(
    NoPII(on_fail="exception"),
    NoInjection(on_fail="exception"),
)


def check_input(raw: str, settings: Settings) -> InputCheck:
    """Cap, then screen, a user message before it travels anywhere.

    Order matters: the cap runs first so a 5,000-character injection attempt is
    screened in its truncated form rather than scanned in full, and PII is screened
    before injection so a message that is both never has its text quoted back in a
    refusal.
    """
    text, truncated = v.cap_question(raw, settings.max_question_chars)
    if not settings.guardrails_enabled:
        return InputCheck(InputVerdict.OK, text, truncated)

    # on_fail="exception" is the library's way of saying "this must not proceed", so
    # a rejection arrives as a raise rather than a falsy result.
    try:
        _input_guard.validate(text)
    except ValidationError:
        # Re-derive which one tripped rather than parsing the library's error text:
        # the mapping from guard to outcome is this app's decision, not the
        # library's, and PII wins when both match.
        if v.find_pii(text):
            return InputCheck(InputVerdict.PII, "", truncated, GuardId.PII)
        return InputCheck(InputVerdict.INJECTION, "", truncated, GuardId.INJECTION)
    return InputCheck(InputVerdict.OK, text, truncated)


# --- grounding guard (runs before a single token is generated) ---------------


@dataclass(slots=True)
class GroundingCheck:
    """Whether Call A's citation may be used, and why not when it may not."""

    ok: bool
    guard_id: GuardId | None = None
    detail: str = ""


def check_grounding(
    chunk_id: str | None,
    quote: str,
    candidates: dict[str, Chunk],
    publishers: dict[str, Publisher],
    fact_type: FactType | None,
) -> GroundingCheck:
    """Run G-5, G-6 and G-8 on the citation the model chose.

    All three settle *before* generation starts, which is what makes streaming
    compatible with never showing an unverified claim: by the time prose exists, the
    source it must match is already fixed and checked.
    """
    if chunk_id is None or chunk_id not in candidates:
        return GroundingCheck(False, GuardId.CITATION_IN_CANDIDATES, str(chunk_id))

    chunk = candidates[chunk_id]
    if not v.quote_supports(quote, chunk.text):
        return GroundingCheck(False, GuardId.QUOTE_IN_CHUNK, quote[:80])

    publisher = publishers.get(chunk.doc_id)
    if publisher is Publisher.GROWW and fact_type is not None and fact_type not in PLATFORM_FACTS:
        return GroundingCheck(False, GuardId.PUBLISHER_FACT_MATCH, f"{publisher}/{fact_type}")

    return GroundingCheck(True)


# --- streaming output guard --------------------------------------------------


@dataclass(slots=True)
class SentenceVerdict:
    """What to do with one completed sentence."""

    accepted: bool
    guard_id: GuardId | None = None
    detail: str = ""

    @property
    def discards_everything(self) -> bool:
        """Whether the failure invalidates the whole turn, not just this sentence.

        Advice or a performance claim means the answer was heading somewhere it
        should not go, so what is already on screen is retracted. A sentence cap or
        an ungrounded number only invalidates the tail: the validated sentences
        before it are still true and still carry the same citation.
        """
        return self.guard_id in {GuardId.NO_ADVICE, GuardId.NO_PERFORMANCE}


_sentence_guard = Guard(name="mf-sentence").use(
    NoAdvice(on_fail="exception"),
    NoPerformanceClaim(on_fail="exception"),
    NumericGrounding(on_fail="exception"),
)


@dataclass(slots=True)
class SentenceGuard:
    """Validates sentences as they complete, against one fixed source chunk."""

    chunk_text: str
    settings: Settings
    accepted: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Everything validated so far, as it should appear on screen."""
        return " ".join(self.accepted)

    def offer(self, sentence: str) -> SentenceVerdict:
        """Validate one completed sentence, accepting it only if every guard passes."""
        sentence = v.strip_urls(sentence).strip()
        if not sentence:
            return SentenceVerdict(False, GuardId.SENTENCE_CAP, "empty")

        if not self.settings.guardrails_enabled:
            self.accepted.append(sentence)
            return SentenceVerdict(True)

        candidate = f"{self.text} {sentence}".strip()
        if v.exceeds_length(
            candidate, self.settings.answer_max_sentences, self.settings.answer_max_chars
        ):
            return SentenceVerdict(False, GuardId.SENTENCE_CAP, "cap reached")

        try:
            _sentence_guard.validate(sentence, metadata={"chunk_text": self.chunk_text})
        except ValidationError:
            return SentenceVerdict(False, *_classify_sentence_failure(sentence, self.chunk_text))

        self.accepted.append(sentence)
        return SentenceVerdict(True)

    @property
    def is_full(self) -> bool:
        """Whether the cap has been reached, so the stream can be cancelled."""
        return len(self.accepted) >= self.settings.answer_max_sentences


def _classify_sentence_failure(sentence: str, chunk_text: str) -> tuple[GuardId, str]:
    """Map a failure back to the guard that caused it, worst consequence first."""
    if v.contains_advice(sentence):
        return GuardId.NO_ADVICE, "advice language"
    if v.contains_performance_claim(sentence):
        return GuardId.NO_PERFORMANCE, "performance claim"
    missing = v.ungrounded(sentence, chunk_text)
    return GuardId.NUMERIC_GROUNDING, ", ".join(sorted(missing))
