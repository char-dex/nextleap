"""Filter, search, rerank -- the retrieval pipeline, in that order.

The order is the design, and it inverts the usual one. Metadata filtering is
**primary**: a chunk about one scheme's exit load and another scheme's exit load
differ by a single proper noun, so their embeddings are nearly identical and no
similarity measure can be trusted to tell them apart. Scheme and fact type come from
the rules pass, are applied as a hard filter, and only then does ranking order what
survives. Ranking chooses the best passage *within an already-correct candidate set*;
it never chooses which scheme the user meant.

Four stages:

1. **Filter** -- scheme, fact type, plan, publisher. Two passes: fact type may be
   relaxed, scheme never.
2. **Dense search** over the survivors, one FAISS search per query variant.
3. **Reciprocal-rank fusion** across those lists, producing a recall set.
4. **Cross-encoder rerank** of that set, producing precision -- and the score the
   abstain floor is applied to.

**No BM25.** An earlier revision fused a lexical list with the dense one. It was
removed to keep the pipeline to a single ranking signal on a corpus small enough that
the filter does most of the discriminating. The cost is real and worth naming: exact
terms like `1.00%` and `80C` no longer get a lexical channel of their own, so
retrieval leans entirely on `bge-m3` plus the rules-mode rewrite that injects corpus
vocabulary into the query. Query rewriting is doing more work than it used to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core.config import Settings
from app.core.logging import get_logger
from app.corpus.loader import Corpus
from app.embeddings.encoder import Encoder
from app.embeddings.reranker import Reranker
from app.models.schemas import (
    DOC_TYPE_PRIORITY,
    PLATFORM_FACTS,
    Chunk,
    FactType,
    Plan,
    Publisher,
    QuerySpec,
    RetrievalHit,
    SchemeId,
)

logger = get_logger(__name__)


@dataclass(slots=True)
class RetrievalResult:
    """What retrieval decided, including why it decided nothing."""

    hits: list[RetrievalHit] = field(default_factory=list)
    relaxed_fact_type: bool = False
    filtered_out_everything: bool = False
    below_floor: bool = False
    dense_used: bool = False
    reranked: bool = False

    @property
    def is_empty(self) -> bool:
        """Whether the pipeline found nothing usable."""
        return not self.hits


@dataclass(slots=True)
class Retriever:
    """Runs the pipeline for one corpus, with the models it was given."""

    corpus: Corpus
    settings: Settings
    encoder: Encoder | None = None
    reranker: Reranker | None = None

    # --- stage 1: filter ----------------------------------------------------

    def candidate_rows(self, spec: QuerySpec) -> tuple[list[int], bool]:
        """Rows eligible for this question, and whether the fact type was relaxed.

        Two passes. If scheme + fact type yields nothing, the fact-type predicate is
        dropped and the scheme kept -- the asymmetry is the point. The scheme is what
        the user said and the thing that must never be guessed; the fact type is a
        keyword heuristic, and a chunk may simply have been tagged under a
        neighbouring type. Relaxing the heuristic recovers a correct answer;
        relaxing the scheme invents a wrong one.
        """
        strict = [
            row
            for row, chunk in enumerate(self.corpus.chunks)
            if self._eligible(chunk, spec, use_fact_type=True)
        ]
        if strict:
            return strict, False

        relaxed = [
            row
            for row, chunk in enumerate(self.corpus.chunks)
            if self._eligible(chunk, spec, use_fact_type=False)
        ]
        return relaxed, bool(relaxed)

    def _eligible(self, chunk: Chunk, spec: QuerySpec, *, use_fact_type: bool) -> bool:
        if spec.scheme is not None and chunk.schemes and spec.scheme not in chunk.schemes:
            return False
        if use_fact_type and spec.fact_type is not None and spec.fact_type not in chunk.fact_types:
            return False
        if spec.plan is not None and chunk.plan is not None and chunk.plan != spec.plan:
            return False
        return self._publisher_allows(chunk, spec.fact_type)

    def _publisher_allows(self, chunk: Chunk, fact_type: FactType | None) -> bool:
        """G-8 as a pre-filter, not only as an output check.

        Offering a model a chunk it is forbidden to cite costs a round trip and turns
        a correct answer into an abstain, so the ineligible ones never reach it.
        """
        if fact_type is None or fact_type in PLATFORM_FACTS:
            return True
        doc = self.corpus.docs.get(chunk.doc_id)
        return doc is None or doc.publisher is not Publisher.GROWW

    # --- stages 2-5 ---------------------------------------------------------

    def retrieve(self, spec: QuerySpec) -> RetrievalResult:
        """Run the whole pipeline for one question."""
        rows, relaxed = self.candidate_rows(spec)
        if not rows:
            return RetrievalResult(filtered_out_everything=True, relaxed_fact_type=relaxed)

        # Each query variant contributes its own ranked list, so a paraphrase that
        # finds the right passage can lift it even when the literal question does not.
        # The raw question is searched alongside the rewrite: a rewrite is an
        # improvement on average, not on every question.
        ranked_lists: list[list[int]] = []
        dense_scores: dict[int, float] = {}
        variants = [spec.search_text, *spec.expansions]
        if spec.raw != spec.search_text:
            variants.append(spec.raw)

        if self.encoder is not None and self.corpus.store is not None:
            for variant in variants:
                results = self._dense(variant, rows)
                if not results:
                    continue
                ranked_lists.append([row for row, _ in sorted(results, key=lambda p: -p[1])])
                for row, score in results:
                    dense_scores[row] = max(dense_scores.get(row, -1.0), score)

        if not ranked_lists:
            # With no dense channel there is no ranking signal at all, so the filtered
            # set is returned in corpus order for the reranker to sort out. This is the
            # degraded path, and it is why EMBEDDING_MODE=off is a debugging setting
            # rather than a supported way to run the app.
            logger.error("No dense results; falling back to unranked filtered candidates")
            ranked_lists.append(rows[: self.settings.rerank_top_n])

        fused = self._fuse(ranked_lists)
        top_rows = sorted(fused, key=lambda r: (-fused[r], self._tie_break(r)))
        top_rows = top_rows[: self.settings.rerank_top_n]

        hits = [
            RetrievalHit(
                chunk=self.corpus.chunks[row],
                dense_score=dense_scores.get(row, 0.0),
                fused_score=fused[row],
            )
            for row in top_rows
        ]

        reranked = False
        if self.reranker is not None and hits:
            try:
                scores = self.reranker.score(spec.search_text, [h.chunk.text for h in hits])
                for hit, score in zip(hits, scores, strict=True):
                    hit.rerank_score = score
                reranked = True
            except Exception as exc:  # noqa: BLE001 -- fall back to the fused order
                logger.error("Rerank failed (%s); using the fused ranking", exc)

        hits.sort(key=lambda h: (-h.ranking_score, self._tie_break_hit(h)))
        hits = hits[: self.settings.retrieval_top_k]

        if not self._clears_floor(hits[0], reranked):
            return RetrievalResult(
                hits=[],
                relaxed_fact_type=relaxed,
                below_floor=True,
                dense_used=bool(dense_scores),
                reranked=reranked,
            )

        return RetrievalResult(
            hits=hits,
            relaxed_fact_type=relaxed,
            dense_used=bool(dense_scores),
            reranked=reranked,
        )

    def _dense(self, text: str, rows: list[int]) -> list[tuple[int, float]]:
        assert self.encoder is not None and self.corpus.store is not None
        try:
            vector = self.encoder.encode([text])[0]
        except Exception as exc:  # noqa: BLE001 -- BM25 still answers
            logger.error("Embedding failed (%s); continuing with BM25 only", exc)
            return []
        hits = self.corpus.store.search(
            np.asarray(vector), k=self.settings.rerank_top_n, allowed=rows
        )
        return [(hit.index, hit.score) for hit in hits]

    def _fuse(self, ranked_lists: list[list[int]]) -> dict[int, float]:
        """Reciprocal-rank fusion.

        With one ranking signal, RRF is what merges the per-variant lists: the rewrite
        and each expansion produce their own ordering, and rank-based fusion combines
        them without needing the cosines to be comparable across differently-phrased
        queries. It also lets a varying number of variants be fused without re-tuning
        anything.
        """
        k = self.settings.rrf_k
        fused: dict[int, float] = {}
        for ranking in ranked_lists:
            for position, row in enumerate(ranking):
                fused[row] = fused.get(row, 0.0) + 1.0 / (k + position + 1)
        return fused

    def _tie_break(self, row: int) -> tuple[int, str]:
        """Deterministic order for equally-ranked chunks.

        Two equally correct sources must not produce a different citation on each
        run: a stable answer is a testable answer.
        """
        chunk = self.corpus.chunks[row]
        doc = self.corpus.docs.get(chunk.doc_id)
        priority = (
            DOC_TYPE_PRIORITY.index(doc.doc_type)
            if doc and doc.doc_type in DOC_TYPE_PRIORITY
            else len(DOC_TYPE_PRIORITY)
        )
        return priority, chunk.chunk_id

    def _tie_break_hit(self, hit: RetrievalHit) -> tuple[int, str]:
        doc = self.corpus.docs.get(hit.chunk.doc_id)
        priority = (
            DOC_TYPE_PRIORITY.index(doc.doc_type)
            if doc and doc.doc_type in DOC_TYPE_PRIORITY
            else len(DOC_TYPE_PRIORITY)
        )
        return priority, hit.chunk.chunk_id

    def _clears_floor(self, best: RetrievalHit, reranked: bool) -> bool:
        """Whether the best candidate is good enough to answer from.

        When the cross-encoder ran, its score is the gate: it is comparable across
        queries, which is exactly what a threshold needs. An RRF score is not -- it is
        only meaningful relative to the other results for the same query, and rank 1
        of a list of rubbish still ranks 1 -- so without a reranker the floor falls
        back to a raw cosine minimum, which is weaker and known to be.
        """
        if reranked and best.rerank_score is not None:
            return best.rerank_score >= self.settings.min_rerank_score
        return best.dense_score >= self.settings.min_dense_score


def scheme_of(hit: RetrievalHit) -> SchemeId | None:
    """The scheme a hit belongs to, when it belongs to exactly one."""
    return hit.chunk.schemes[0] if len(hit.chunk.schemes) == 1 else None


def plan_of(hit: RetrievalHit) -> Plan | None:
    """The plan a hit belongs to, if any."""
    return hit.chunk.plan
