"""Guarded streaming: release one validated sentence at a time.

Streaming and "nothing unverified reaches the screen" look like opposites. They are
reconciled by never treating a partial sentence as releasable output: deltas
accumulate in a buffer, and a sentence leaves it only once it is complete *and* has
passed every guard that applies to it.

The unit of release is a sentence because that is the smallest span the guards can
judge. "The exit load is 1." is not a claim about 1%, it is half a claim, and a
validator that runs on half a claim is not a validator.

What a failure destroys depends on what failed, which is why `SentenceVerdict`
carries that decision rather than leaving it to the caller:

* an ungrounded number or a hit cap invalidates the **tail** -- what was already
  validated is still true and still carries the same citation;
* advice or a performance claim invalidates the **turn** -- the answer was heading
  somewhere it should not go, and a partial answer on the way there should not stand.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field

from app.core.logging import get_logger
from app.guards.guards import GuardId, SentenceGuard, SentenceVerdict
from app.guards.sentences import take_complete_sentences

logger = get_logger(__name__)


@dataclass(slots=True)
class StreamOutcome:
    """What the guarded stream produced, and what stopped it."""

    sentences: list[str] = field(default_factory=list)
    failed_guard: GuardId | None = None
    discard_all: bool = False
    stopped_early: bool = False
    timed_out: bool = False

    @property
    def text(self) -> str:
        """The validated answer, or empty when the whole turn was discarded."""
        return "" if self.discard_all else " ".join(self.sentences)


async def guarded_stream(
    deltas: AsyncIterator[str], guard: SentenceGuard
) -> AsyncIterator[tuple[str, StreamOutcome]]:
    """Yield each validated sentence as it completes.

    Args:
        deltas: The raw token stream from the phrasing call.
        guard: The sentence guard, bound to the one cited chunk.

    Yields:
        `(sentence, outcome)` for every sentence that passed. The final state of
        `outcome` is also what the caller inspects after the loop ends: it says
        whether the stream stopped on a cap, a guard, or the end of the answer.
    """
    outcome = StreamOutcome()
    buffer = ""

    async for delta in deltas:
        buffer += delta
        complete, buffer = take_complete_sentences(buffer)
        for sentence in complete:
            verdict = guard.offer(sentence)
            if verdict.accepted:
                outcome.sentences.append(guard.accepted[-1])
                yield guard.accepted[-1], outcome
                continue
            _record(outcome, verdict)
            # Closing the source iterator is what makes this a real stop: the
            # provider stops generating, rather than us paying for tokens we have
            # already decided to throw away.
            await _aclose(deltas)
            return
        if guard.is_full:
            outcome.stopped_early = True
            await _aclose(deltas)
            return

    # Whatever is left in the buffer is a final sentence with no terminator.
    if buffer.strip():
        verdict = guard.offer(buffer)
        if verdict.accepted:
            outcome.sentences.append(guard.accepted[-1])
            yield guard.accepted[-1], outcome
        else:
            _record(outcome, verdict)


def _record(outcome: StreamOutcome, verdict: SentenceVerdict) -> None:
    outcome.failed_guard = verdict.guard_id
    outcome.discard_all = verdict.discards_everything
    outcome.stopped_early = True
    if verdict.discards_everything:
        # Not merely unshown: cleared, so no later step can render a fragment of an
        # answer that was on its way to being advice.
        outcome.sentences.clear()
    logger.info("Stream stopped by %s (%s)", verdict.guard_id, verdict.detail)


async def _aclose(iterator: AsyncIterator[str]) -> None:
    close = getattr(iterator, "aclose", None)
    if close is not None:
        try:
            await close()
        except Exception as exc:  # noqa: BLE001 -- a failed cancel must not fail the turn
            logger.debug("Stream close raised: %s", exc)


def collect(pairs: Iterator[tuple[str, StreamOutcome]]) -> StreamOutcome:
    """Drain a guarded stream when the caller does not want it incrementally.

    Used by the evaluation harness and the tests: the same code path, without a UI
    to paint into.
    """
    outcome = StreamOutcome()
    for _, current in pairs:
        outcome = current
    return outcome
