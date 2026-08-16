"""The one place an outcome is decided.

Not a prompt, not a chain of `if`s scattered across the UI: one object, whose
branches map one-to-one onto `Outcome`, and whose order is fixed rather than
incidental. This module is the compliance-readable summary of the whole app -- if you
want to know what it can do to a message, read `answer` and `_precedence`.

Order matters and is asserted in tests:

    PII -> injection -> comparison -> out-of-corpus -> advice -> performance -> factual

PII first, so the text never travels and no refusal has to quote it. Out-of-corpus
ahead of advice because "I don't cover SBI funds" is more useful than "I don't give
advice" when both are true.

Two asymmetries are deliberate:

* **Refusal wins ties.** If the rules say advice and the router says factual, the
  answer is a refusal. Wrongly refusing costs a mildly annoyed user; wrongly
  answering is investment advice from an unlicensed system.
* **The model is the least-trusted component.** It classifies and it phrases. It
  never decides which scheme was meant, never picks the link, and never ships a
  sentence the guards have not cleared.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import date

from app.agents import answerer, router
from app.core.config import Settings
from app.core.logging import get_logger
from app.corpus.loader import Corpus
from app.guards.guards import InputVerdict, SentenceGuard, check_grounding, check_input
from app.guards.validators import contains_advice, contains_performance_claim
from app.models.schemas import (
    AssistantReply,
    Citation,
    FactType,
    Outcome,
    QuerySpec,
    RetrievalHit,
    SchemeId,
)
from app.retrieval.rewrite import apply_model_rewrite, build_query_spec, secondary_fact_types
from app.retrieval.search import Retriever
from app.services import templates as T
from app.services.freshness import assess
from app.services.streaming import StreamOutcome, guarded_stream

logger = get_logger(__name__)


@dataclass(slots=True)
class TurnState:
    """The only thing that crosses a turn boundary.

    One scheme id, and only when the *user* named it. A router hint never sets it,
    because a model guess that becomes conversational state is a wrong answer with a
    long tail. `Clear` resets it with the transcript.
    """

    carried_scheme: SchemeId | None = None

    def remember(self, spec: QuerySpec) -> None:
        """Update the carry-over, but only from an explicit mention."""
        if spec.scheme_source == "explicit" and spec.scheme is not None:
            self.carried_scheme = spec.scheme

    def clear(self) -> None:
        """Forget the carried scheme."""
        self.carried_scheme = None


@dataclass(slots=True)
class Pipeline:
    """Runs one turn, from raw text to a rendered reply."""

    corpus: Corpus
    retriever: Retriever
    settings: Settings
    provider_available: bool = True
    state: TurnState = field(default_factory=TurnState)

    # --- the decision ------------------------------------------------------

    async def answer(
        self, raw: str, on_sentence: Callable[[str], None] | None = None
    ) -> AssistantReply:
        """Run a turn and return its reply, ignoring the incremental events.

        The evaluation harness and the tests use this. A UI wants :meth:`run`
        instead, so that painting happens on its own thread.
        """
        reply: AssistantReply | None = None
        async for kind, payload in self.run(raw):
            if kind == "sentence" and on_sentence is not None:
                on_sentence(payload)  # type: ignore[arg-type]
            elif kind == "reply":
                reply = payload  # type: ignore[assignment]
        assert reply is not None
        return reply

    async def run(self, raw: str) -> AsyncIterator[tuple[str, object]]:
        """Decide and produce one turn as a stream of events.

        Yields:
            `("sentence", str)` for each validated sentence as it is released, then
            exactly one `("reply", AssistantReply)`.

        A generator rather than a callback because of where the work happens: the
        pipeline runs on the shared event loop in a background thread, and a UI
        callback invoked from there has no Streamlit script context -- painting from
        it raises `NoSessionContext`. Yielding lets the caller consume events on its
        own thread, which is the only thread allowed to draw.
        """
        if not raw or not raw.strip():
            yield "reply", self._template(Outcome.WELCOME, T.WELCOME)
            return

        check = check_input(raw, self.settings)
        if check.verdict is InputVerdict.PII:
            yield "reply", self._template(Outcome.REFUSE_PII, T.REFUSE_PII)
            return
        if check.verdict is InputVerdict.INJECTION:
            yield (
                "reply",
                self._template(Outcome.REFUSE_INJECTION, T.REFUSE_INJECTION, T.AMFI_INVESTOR_URL),
            )
            return

        question = check.text
        spec = build_query_spec(question, carried_scheme=self.state.carried_scheme)

        early = self._precedence(question, spec)
        if early is not None:
            self.state.remember(spec)
            yield "reply", early
            return

        verdict = None
        if self.provider_available and self.settings.router_mode != "rules_first_only":
            verdict = await router.route(question, self.settings)
        if verdict is not None:
            # The router may not overrule the alias table on *scope*. It called
            # "exit load on HDFC Top 100" out-of-scope because the AMC renamed that
            # scheme, and "AUM of HDFC Flexi Cap" out-of-scope because it could not
            # answer it -- in both cases the rules had already resolved a scheme that
            # is very much in scope. Refusals still win ties; a scope claim does not,
            # because scope is a lookup and the lookup already succeeded.
            intent = verdict.intent
            if intent == "out_of_scope" and spec.scheme is not None:
                logger.info("Ignoring router out_of_scope: rules resolved %s", spec.scheme.value)
                intent = "factual"
            if intent in {"advice", "performance", "comparison", "out_of_scope", "meta"}:
                yield "reply", self._from_intent(intent, spec)
                return
            if self.settings.query_rewrite_mode == "hybrid":
                spec = apply_model_rewrite(
                    spec,
                    verdict.rewritten_query,
                    verdict.expansions,
                    self.settings.query_expansion_n,
                )

        self.state.remember(spec)

        # No resolved fact type means the app does not know what is being asked. It
        # must not retrieve on hope: the seven supported types are the whole scope,
        # and "I don't have that one" is the honest reply. This also closes the gap
        # where a disguised advice question no lexicon caught would otherwise reach
        # retrieval and come back with a passage.
        if spec.fact_type is None:
            yield (
                "reply",
                self._template(
                    Outcome.ABSTAIN_UNSUPPORTED_FACT,
                    T.ABSTAIN_UNSUPPORTED_FACT,
                    T.AMFI_INVESTOR_URL,
                    spec,
                ),
            )
            return

        if spec.scheme is None and self._needs_a_scheme(spec):
            yield "reply", self._template(Outcome.ASK_SCHEME, T.ASK_SCHEME)
            return

        result = self.retriever.retrieve(spec)
        if result.is_empty:
            outcome = (
                Outcome.ABSTAIN_NO_SUPPORT
                if result.below_floor
                else Outcome.ABSTAIN_UNSUPPORTED_FACT
            )
            text = T.ABSTAIN_NO_SUPPORT if result.below_floor else T.ABSTAIN_UNSUPPORTED_FACT
            yield "reply", self._template(outcome, text, T.AMFI_INVESTOR_URL, spec)
            return

        if self._plan_is_ambiguous(spec, result.hits):
            yield "reply", self._template(Outcome.ASK_PLAN, T.ASK_PLAN, None, spec)
            return

        if not self.provider_available:
            yield "reply", self._degraded(result.hits[0], spec)
            return

        async for event in self._generate(question, spec, result.hits):
            yield event

    # --- precedence --------------------------------------------------------

    def _precedence(self, question: str, spec: QuerySpec) -> AssistantReply | None:
        """The deterministic decisions, in their fixed order, with no model call.

        Everything here is decided by rules alone, which is why an advice question
        costs nothing and why the order can be asserted rather than hoped for.
        """
        if spec.mentions_multiple_schemes:
            return self._template(Outcome.REFUSE_COMPARISON, T.REFUSE_COMPARISON)
        if spec.mentions_unknown_scheme and spec.scheme is None:
            return self._template(
                Outcome.ABSTAIN_OUT_OF_CORPUS, T.ABSTAIN_OUT_OF_CORPUS, T.AMFI_INVESTOR_URL
            )
        if contains_advice(question):
            return self._template(Outcome.REFUSE_ADVICE, T.REFUSE_ADVICE, T.AMFI_INVESTOR_URL)
        if contains_performance_claim(question):
            return self._template(
                Outcome.REFUSE_PERFORMANCE, T.REFUSE_PERFORMANCE, T.HDFC_FACTSHEET_URL
            )
        return None

    def _from_intent(self, intent: str, spec: QuerySpec) -> AssistantReply:
        """Map a router intent onto its template. Refusal wins ties by construction."""
        mapping = {
            "advice": (Outcome.REFUSE_ADVICE, T.REFUSE_ADVICE, T.AMFI_INVESTOR_URL),
            "performance": (Outcome.REFUSE_PERFORMANCE, T.REFUSE_PERFORMANCE, T.HDFC_FACTSHEET_URL),
            "comparison": (Outcome.REFUSE_COMPARISON, T.REFUSE_COMPARISON, None),
            "out_of_scope": (
                Outcome.ABSTAIN_OUT_OF_CORPUS,
                T.ABSTAIN_OUT_OF_CORPUS,
                T.AMFI_INVESTOR_URL,
            ),
            "meta": (Outcome.META, T.META, None),
        }
        outcome, text, url = mapping[intent]
        return self._template(outcome, text, url, spec)

    def _needs_a_scheme(self, spec: QuerySpec) -> bool:
        """Whether this question is meaningless without knowing which scheme."""
        return spec.fact_type is not None and spec.fact_type not in {
            FactType.STATEMENT_HOWTO,
            FactType.TAX_DOC_HOWTO,
        }

    def _plan_is_ambiguous(self, spec: QuerySpec, hits: list[RetrievalHit]) -> bool:
        """Whether the answer would differ by plan and the user did not say which.

        Only for facts that actually differ. An exit load is the same in both plans;
        an expense ratio is not, and picking one silently would be the wrong-number
        failure in a new costume.
        """
        if spec.plan is not None or spec.fact_type is not FactType.EXPENSE_RATIO:
            return False
        plans = {hit.chunk.plan for hit in hits if hit.chunk.plan is not None}
        return len(plans) > 1

    # --- generation --------------------------------------------------------

    async def _generate(
        self, question: str, spec: QuerySpec, hits: list[RetrievalHit]
    ) -> AsyncIterator[tuple[str, object]]:
        """Call A, then the guarded stream of Call B, as events."""
        candidates = {hit.chunk.chunk_id: hit.chunk for hit in hits}
        grounding = await answerer.ground(question, [h.chunk for h in hits], self.settings)

        if grounding is None:
            yield "reply", self._degraded(hits[0], spec)
            return
        if grounding.citation_chunk_id is None:
            yield (
                "reply",
                self._template(
                    Outcome.ABSTAIN_NO_SUPPORT, T.ABSTAIN_NO_SUPPORT, T.AMFI_INVESTOR_URL, spec
                ),
            )
            return

        check = check_grounding(
            grounding.citation_chunk_id,
            grounding.supporting_quote,
            candidates,
            self.corpus.publisher_map(),
            spec.fact_type,
        )
        if not check.ok:
            logger.info("Grounding rejected by %s (%s)", check.guard_id, check.detail)
            yield (
                "reply",
                self._template(
                    Outcome.ABSTAIN_NO_SUPPORT, T.ABSTAIN_NO_SUPPORT, T.AMFI_INVESTOR_URL, spec
                ),
            )
            return

        chunk = candidates[grounding.citation_chunk_id]
        guard = SentenceGuard(chunk.text, self.settings)
        outcome = StreamOutcome()

        deltas: AsyncIterator[str] = answerer.phrase(question, chunk, self.settings)
        async for sentence, current in guarded_stream(deltas, guard):
            outcome = current
            yield "sentence", sentence

        if outcome.discard_all:
            # E-49, second branch: advice or a performance claim means the turn went
            # wrong, not just its tail, so whatever was on screen is withdrawn.
            reply = self._template(
                Outcome.REFUSE_ADVICE
                if outcome.failed_guard is not None and outcome.failed_guard.value == "G-9"
                else Outcome.REFUSE_PERFORMANCE,
                T.REFUSE_ADVICE
                if outcome.failed_guard is not None and outcome.failed_guard.value == "G-9"
                else T.REFUSE_PERFORMANCE,
                T.AMFI_INVESTOR_URL,
                spec,
            )
            reply.retracted = True
            yield "reply", reply
            return

        if not outcome.text.strip():
            yield "reply", self._degraded(hits[0], spec)
            return

        yield "reply", self._answer(outcome.text, chunk.chunk_id, spec)

    def _degraded(self, hit: RetrievalHit, spec: QuerySpec) -> AssistantReply:
        """No model, but retrieval worked: show the passage and its citation.

        The value here is the citation, not the prose. Handing the user the right
        official page is more useful than an error, and it is the one place a
        facts-only design gets an easy win over a chat-shaped one.
        """
        excerpt = hit.chunk.text.strip()
        if len(excerpt) > self.settings.answer_max_chars:
            excerpt = excerpt[: self.settings.answer_max_chars].rsplit(" ", 1)[0] + "…"
        return self._build(
            Outcome.DEGRADED, f"{T.DEGRADED_PREFIX}\n\n> {excerpt}", hit.chunk.chunk_id, spec
        )

    # --- reply construction -------------------------------------------------

    def _answer(self, text: str, chunk_id: str, spec: QuerySpec) -> AssistantReply:
        reply = self._build(Outcome.ANSWER, text, chunk_id, spec)
        extra = secondary_fact_types(spec.raw)
        if extra:
            # A separate field, not appended to the answer: the sentence cap applies
            # to what the app *claims*, and a note about what it did not answer is
            # not a claim. Folding it into the text made a 3-sentence answer look
            # like a 4-sentence one to anything that counts.
            names = ", ".join(f.value.replace("_", " ") for f in extra)
            reply.footnote = T.SECOND_FACT_NOTE.format(facts=names)
        return reply

    def _build(
        self, outcome: Outcome, text: str, chunk_id: str, spec: QuerySpec | None
    ) -> AssistantReply:
        chunk = self.corpus.chunk(chunk_id)
        assert chunk is not None
        doc = self.corpus.doc_of(chunk)
        return AssistantReply(
            outcome=outcome,
            text=text,
            citation=Citation(
                url=doc.url,
                title=doc.title,
                publisher=doc.publisher,
                doc_id=doc.doc_id,
                chunk_id=chunk_id,
            ),
            scheme=spec.scheme if spec else None,
            scheme_was_carried=bool(spec and spec.scheme_source == "carried"),
            sources_updated_at=self.corpus.manifest.built_at,
        )

    def _template(
        self,
        outcome: Outcome,
        text: str,
        educational_url: str | None = None,
        spec: QuerySpec | None = None,
    ) -> AssistantReply:
        return AssistantReply(
            outcome=outcome,
            text=text,
            educational_url=educational_url,
            scheme=spec.scheme if spec else None,
            scheme_was_carried=bool(spec and spec.scheme_source == "carried"),
            sources_updated_at=self.corpus.manifest.built_at,
        )

    # --- for the UI ---------------------------------------------------------

    @property
    def freshness(self):
        """Snapshot age, for the date line and the staleness banner."""
        return assess(self.corpus.manifest, self.settings.snapshot_stale_days)

    @property
    def sources_date(self) -> date:
        """The snapshot date shown on every answer."""
        return self.corpus.manifest.built_at
