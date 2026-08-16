"""Application configuration.

Settings come from environment variables, falling back to a local `.env` file.
Access them through :func:`get_settings` rather than instantiating `Settings`
directly -- the result is cached, so the file is read once per process.

Unlike the other two apps in this repo there is no `st.secrets` bridge: this one
runs in a local container started with `--env-file`, never on Streamlit Community
Cloud, so the environment is the only source and `ui/` needs no involvement.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProvider = Literal[
    "groq",
    "openrouter",
    "openai",
    "anthropic",
    "ollama",
    "gemini",
    "foundry",
]
StructuredOutputMode = Literal["json_schema", "json_object", "prompt"]
EmbeddingMode = Literal["local", "hosted", "off"]
RerankMode = Literal["local", "off"]
QueryRewriteMode = Literal["rules", "hybrid", "off"]
RouterMode = Literal["rules_first", "always_model"]


class Settings(BaseSettings):
    """Runtime configuration, validated on load.

    Attributes:
        model_provider: Which Agent Framework chat client backs the router and the
            two answer calls. Each value maps to one client, and only the
            credentials for the selected one need to be set.
        model_name: Provider-native model id, so swapping models is config-only.
        model_temperature: Sampling temperature. Low by default and *zero* for the
            router and grounding calls (see :attr:`deterministic_steps`), because
            those two steps are asserted on in tests and a wandering classifier
            makes the evaluation set meaningless.
        max_tokens: Default output cap.
        structured_output_mode: How hard the router and grounding steps lean on the
            provider for JSON. ``json_object`` is the widest-compatibility default.
        router_max_tokens: Output cap for one routing verdict. It also carries the
            query rewrite, so it is larger than a bare classification would need.
        grounding_max_tokens: Output cap for the chunk id and the supporting quote.
        answer_max_tokens: Output cap for the streamed phrasing call.
        deterministic_steps: Whether the router and grounding calls are pinned to
            temperature 0 regardless of :attr:`model_temperature`. Off is for
            experimenting; every test that asserts a routing outcome assumes on.
        embedding_mode: ``local`` (the default) runs bge-m3 in this process;
            ``hosted`` points the same model id at an OpenAI-compatible
            ``/v1/embeddings`` endpoint through the OpenAI SDK, for a container
            without torch; ``off`` disables dense retrieval and leaves BM25 alone.
            All three answer questions.
        embedding_base_url: Endpoint for ``hosted`` mode.
        embedding_api_key: Credential for ``hosted`` mode.
        embedding_model_id: Must match the id recorded in the corpus manifest, or
            dense retrieval disables itself rather than comparing vectors from two
            different models -- which fails silently and looks like bad retrieval.
        rerank_mode: ``local`` cross-encoder rerank, or ``off``.
        rerank_model_id: ``bge-reranker-v2-m3``. Measured on the target machine it
            costs ~0.9s for 12 pairs against ~0.3s for ``bge-reranker-base``, and
            ~2.4GB resident alongside bge-m3 against ~2.1GB -- both inside an 8GB
            Docker VM. It buys markedly sharper discrimination, which is the whole
            reason the rerank stage exists on a corpus of near-duplicates.
            ``BAAI/bge-reranker-base`` remains a one-variable swap for a smaller box.
        rerank_top_n: How many candidates the cross-encoder scores. The first dial
            to turn if latency misses the budget.
        retrieval_top_k: How many reranked chunks reach the grounding call.
        rrf_k: Reciprocal-rank-fusion constant.
        min_rerank_score: Primary abstain gate, calibrated by
            ``scripts/eval.py --sweep`` rather than chosen: every value from -10 to 0
            answers all 15 answerable questions and abstains on all 3 out-of-corpus
            ones, and at +1 the app answers nothing at all. -4.0 sits inside that
            band with margin rather than on the cliff edge. A cross-encoder score is
            comparable across queries, which is what a threshold needs; a fused rank
            is not, because rank 1 of a bad list still ranks 1.

            Worth knowing: in this evaluation the floor never fires, because the
            out-of-corpus questions are caught earlier by the scheme filter. It is
            insurance against a question that passes the filter and still has no
            good passage, not the main line of defence.
        min_dense_score: Fallback abstain gate when reranking is off. Weaker than
            the reranker gate, because a cosine is comparable across queries only
            loosely.
        query_rewrite_mode: ``rules`` canonicalisation only, ``hybrid`` adds
            model-generated paraphrases from the router call, ``off`` is the control
            condition for measuring whether rewriting helps at all.
        query_expansion_n: Cap on model-generated alternate phrasings.
        answer_max_sentences: The hard sentence cap, enforced on the stream.
        answer_max_chars: Backs the sentence cap. "Three sentences" is gameable by a
            model that never presses full stop.
        max_question_chars: Input cap.
        snapshot_stale_days: Age past which the UI shows a staleness banner.
        stream_timeout_seconds: Bounds the phrasing stream.
        embed_timeout_seconds: Bounds one hosted embedding call.
        rerank_timeout_seconds: Bounds one rerank pass.
        request_timeout_seconds: Bounds the two non-streamed model calls.
        router_mode: ``rules_first`` lets deterministic rules short-circuit obvious
            refusals with no model call; ``always_model`` exists to evaluate the
            router in isolation.
        guardrails_enabled: Master switch. Off is for debugging only and the UI says
            so loudly, because every promise this app makes is a guard.
        corpus_dir: Where the committed snapshot lives.
        log_level: Root level for this application's loggers.
    """

    # --- provider ---
    model_provider: ModelProvider = "groq"
    model_name: str = "llama-3.3-70b-versatile"
    model_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    structured_output_mode: StructuredOutputMode = "json_object"

    router_max_tokens: int = Field(default=192, gt=0)
    grounding_max_tokens: int = Field(default=256, gt=0)
    answer_max_tokens: int = Field(default=256, gt=0)
    deterministic_steps: bool = True

    # --- retrieval models ---
    embedding_mode: EmbeddingMode = "local"
    embedding_model_id: str = "BAAI/bge-m3"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None

    rerank_mode: RerankMode = "local"
    rerank_model_id: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = Field(default=12, gt=0)

    # --- retrieval shape ---
    retrieval_top_k: int = Field(default=4, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    min_rerank_score: float = -4.0
    min_dense_score: float = 0.35

    query_rewrite_mode: QueryRewriteMode = "hybrid"
    query_expansion_n: int = Field(default=2, ge=0, le=5)

    # --- answer shape ---
    answer_max_sentences: int = Field(default=3, gt=0)
    answer_max_chars: int = Field(default=600, gt=0)
    max_question_chars: int = Field(default=500, gt=0)
    snapshot_stale_days: int = Field(default=90, gt=0)

    # --- timeouts ---
    stream_timeout_seconds: int = Field(default=60, gt=0)
    embed_timeout_seconds: int = Field(default=20, gt=0)
    rerank_timeout_seconds: int = Field(default=20, gt=0)
    request_timeout_seconds: int = Field(default=45, gt=0)

    # --- behaviour switches ---
    router_mode: RouterMode = "rules_first"
    guardrails_enabled: bool = True

    # --- paths ---
    corpus_dir: str = "corpus"

    # --- credentials ---
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_host: str = "http://localhost:11434"
    azure_ai_project_endpoint: str | None = None

    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loading them on first call."""
    return Settings()
