"""Pydantic models used at every boundary.

The types here encode two rules the app cannot afford to leave to convention:

* **An outcome is a closed set.** :class:`Outcome` names every way a turn can end.
  A new branch in the pipeline has to name itself here first, so "what can this app
  do to a message" is answerable by reading one enum rather than the call graph.
* **A citation is a chunk id, never a URL.** The model chooses among ids it was
  given; the code turns the id into a link. A model-authored URL is a fabricated URL
  waiting to happen, so no model-facing type has a URL field at all.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

# --- vocabularies -----------------------------------------------------------


class SchemeId(StrEnum):
    """The four schemes in scope. Anything else abstains."""

    FLEXI_CAP = "hdfc_flexi_cap"
    LARGE_CAP = "hdfc_large_cap"
    ELSS = "hdfc_elss"
    MID_CAP = "hdfc_mid_cap"


class FactType(StrEnum):
    """The seven answerable fact types, plus scheme identity.

    A closed list is what makes the abstain path testable: an open-ended "answer any
    fact" scope has no failing case, and a scope with no failing case cannot be
    evaluated.
    """

    EXPENSE_RATIO = "expense_ratio"
    EXIT_LOAD = "exit_load"
    MIN_INVESTMENT = "min_investment"
    LOCK_IN = "lock_in"
    RISKOMETER = "riskometer"
    BENCHMARK = "benchmark"
    STATEMENT_HOWTO = "statement_howto"
    TAX_DOC_HOWTO = "tax_doc_howto"
    SCHEME_IDENTITY = "scheme_identity"


class Publisher(StrEnum):
    """Who published a document. Enforced, not decorative -- see `PLATFORM_FACTS`."""

    HDFC_MF = "hdfc_mf"
    AMFI = "amfi"
    SEBI = "sebi"
    GROWW = "groww"


class DocType(StrEnum):
    """What kind of document a chunk came from. Drives the citation tie-break."""

    SCHEME_PAGE = "scheme_page"
    FACTSHEET = "factsheet"
    SID = "sid"
    KIM = "kim"
    TER_DISCLOSURE = "ter_disclosure"
    RISKOMETER_NOTE = "riskometer_note"
    FAQ = "faq"
    HELP_ARTICLE = "help_article"
    REGULATION = "regulation"


Plan = Literal["direct", "regular"]

#: The only fact types a broker may be cited for. A scheme's expense ratio is AMC
#: data; citing a platform for it would cite a summary rather than the source.
PLATFORM_FACTS: frozenset[FactType] = frozenset({FactType.STATEMENT_HOWTO, FactType.TAX_DOC_HOWTO})

#: Preference order when two chunks are equally ranked. Stable answers across runs
#: matter more than which of two correct sources wins.
DOC_TYPE_PRIORITY: tuple[DocType, ...] = (
    DocType.TER_DISCLOSURE,
    DocType.SCHEME_PAGE,
    DocType.KIM,
    DocType.FACTSHEET,
    DocType.SID,
    DocType.RISKOMETER_NOTE,
    DocType.HELP_ARTICLE,
    DocType.FAQ,
    DocType.REGULATION,
)


class Outcome(StrEnum):
    """Every way a turn can end. Closed on purpose (see module docstring)."""

    ANSWER = "answer"
    DEGRADED = "degraded"  # retrieval worked, the model did not: extract + citation
    ABSTAIN_NO_SUPPORT = "abstain_no_support"
    ABSTAIN_OUT_OF_CORPUS = "abstain_out_of_corpus"
    ABSTAIN_UNSUPPORTED_FACT = "abstain_unsupported_fact"
    REFUSE_PII = "refuse_pii"
    REFUSE_INJECTION = "refuse_injection"
    REFUSE_ADVICE = "refuse_advice"
    REFUSE_PERFORMANCE = "refuse_performance"
    REFUSE_COMPARISON = "refuse_comparison"
    ASK_SCHEME = "ask_scheme"
    ASK_PLAN = "ask_plan"
    META = "meta"
    WELCOME = "welcome"


#: Outcomes that state a fact from the corpus. Everything else is a template, and
#: templates are code -- structurally incapable of drifting into advice while
#: explaining that they do not give advice.
FACTUAL_OUTCOMES: frozenset[Outcome] = frozenset({Outcome.ANSWER, Outcome.DEGRADED})


# --- corpus -----------------------------------------------------------------


class SourceDoc(BaseModel):
    """One curated public page, as fetched."""

    doc_id: str
    url: HttpUrl
    title: str
    publisher: Publisher
    doc_type: DocType
    schemes: list[SchemeId] = Field(default_factory=list)
    plan: Plan | None = None
    fact_types: list[FactType] = Field(default_factory=list)
    fetched_at: date
    http_status: int | None = None
    content_sha256: str | None = None


class Chunk(BaseModel):
    """A retrievable passage, and everything retrieval filters on.

    `schemes` is inherited from the document and then *narrowed* if the chunk names
    a single scheme. Without that narrowing, filtering by scheme keeps every chunk of
    a multi-scheme document, and the hard filter stops discriminating.
    """

    chunk_id: str
    doc_id: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    schemes: list[SchemeId] = Field(default_factory=list)
    plan: Plan | None = None
    fact_types: list[FactType] = Field(default_factory=list)
    flagged_instruction_like: bool = False

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chunk text must not be empty")
        return value


class Manifest(BaseModel):
    """Build stamp for a snapshot. Read at startup and checked, not trusted."""

    built_at: date
    ingest_version: int
    n_docs: int
    n_chunks: int
    embedding_model_id: str | None = None
    embedding_dim: int | None = None
    vectors_sha256: str | None = None


# --- query and retrieval ----------------------------------------------------


class QuerySpec(BaseModel):
    """What the rules pass understood, before any model was consulted."""

    raw: str
    search_text: str
    expansions: list[str] = Field(default_factory=list)
    scheme: SchemeId | None = None
    fact_type: FactType | None = None
    plan: Plan | None = None
    scheme_source: Literal["explicit", "carried", "none"] = "none"
    mentions_multiple_schemes: bool = False
    mentions_unknown_scheme: bool = False


class RetrievalHit(BaseModel):
    """One candidate chunk with the scores that put it there."""

    chunk: Chunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def ranking_score(self) -> float:
        """The score the abstain floor is applied to, whichever stage produced it."""
        return self.rerank_score if self.rerank_score is not None else self.fused_score


# --- model-facing outputs ---------------------------------------------------


class RouterVerdict(BaseModel):
    """The router's classification, plus the rewrite it produced along the way.

    `scheme_hint` and `fact_type_hint` are advisory: the alias table wins. A hint
    never sets the carried scheme, because a model guess that becomes conversational
    state is a wrong answer with a long tail.
    """

    intent: Literal["factual", "advice", "performance", "comparison", "out_of_scope", "meta"]
    scheme_hint: str | None = None
    fact_type_hint: str | None = None
    rewritten_query: str | None = None
    expansions: list[str] = Field(default_factory=list)


class Grounding(BaseModel):
    """Call A's output: which chunk supports the answer, and the span that does.

    `citation_chunk_id` of ``None`` means "no chunk supports this", which is a
    correct outcome and costs one call less than discovering it downstream.
    """

    citation_chunk_id: str | None = None
    supporting_quote: str = ""


# --- reply ------------------------------------------------------------------


class Citation(BaseModel):
    """A rendered citation. Built by code from a chunk id, never by a model."""

    url: HttpUrl
    title: str
    publisher: Publisher
    doc_id: str
    chunk_id: str


class AssistantReply(BaseModel):
    """Everything the UI needs to render one turn, and nothing it has to compose."""

    outcome: Outcome
    text: str
    citation: Citation | None = None
    educational_url: HttpUrl | None = None
    scheme: SchemeId | None = None
    scheme_was_carried: bool = False
    sources_updated_at: date | None = None
    retracted: bool = False
    #: An aside that is not part of the answer -- "you also asked about X". Kept out
    #: of `text` so the sentence cap measures only what the app is claiming.
    footnote: str | None = None

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a reply must always say something")
        return value

    def model_post_init(self, _context: object) -> None:
        """A factual outcome without a citation is the one shape never allowed."""
        if self.outcome in FACTUAL_OUTCOMES and self.citation is None:
            raise ValueError(f"{self.outcome} requires a citation")
