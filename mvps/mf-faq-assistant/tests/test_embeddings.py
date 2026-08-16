"""Encoder and reranker modes, singletons, and degradation (E-43 … E-48)."""

import numpy as np
import pytest

from app.core.config import Settings
from app.embeddings import encoder as enc_mod
from app.embeddings import reranker as rr_mod
from app.embeddings.encoder import HostedEncoder, get_encoder, reset_encoder
from app.embeddings.reranker import get_reranker, reset_reranker
from app.embeddings.warmup import warm_up


@pytest.fixture(autouse=True)
def _clean_singletons():
    reset_encoder()
    reset_reranker()
    yield
    reset_encoder()
    reset_reranker()


class FakeEncoder:
    model_id = "fake/encoder"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.ones((len(texts), 4), dtype=np.float32)


class FakeReranker:
    model_id = "fake/reranker"

    def __init__(self):
        self.calls = 0

    def score(self, query, passages):
        self.calls += 1
        return [1.0] * len(passages)


# --- modes ------------------------------------------------------------------


def test_off_means_no_encoder_and_no_reranker():
    settings = Settings(embedding_mode="off", rerank_mode="off")
    assert get_encoder(settings) is None
    assert get_reranker(settings) is None


def test_hosted_mode_without_a_url_degrades_rather_than_raising():
    # A misconfigured endpoint must not take the app down: BM25 still answers.
    assert get_encoder(Settings(embedding_mode="hosted", embedding_base_url=None)) is None


def test_hosted_encoder_normalises_what_the_endpoint_returns(monkeypatch):
    class FakeEmbeddings:
        def create(self, model, input):  # noqa: A002 -- the SDK's parameter name
            return type("R", (), {"data": [type("E", (), {"embedding": [3.0, 4.0]})()]})()

    class FakeClient:
        embeddings = FakeEmbeddings()

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FakeClient())
    vectors = HostedEncoder("BAAI/bge-m3", "https://x/v1", None, 20).encode(["q"])
    # 3-4-5 triangle. Normalisation happens here rather than being trusted from the
    # endpoint, so hosted and local vectors compare against the same stored corpus.
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_hosted_encoder_failure_is_reported_not_swallowed(monkeypatch):
    class FailingClient:
        class embeddings:  # noqa: N801
            @staticmethod
            def create(**kwargs):
                raise OSError("connection reset")

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FailingClient())
    from app.core.exceptions import ModelUnavailableError

    with pytest.raises(ModelUnavailableError):
        HostedEncoder("BAAI/bge-m3", "https://x/v1", None, 20).encode(["q"])


def test_a_failing_local_model_degrades_to_none(monkeypatch):
    def boom(model_id):
        raise RuntimeError("no weights in the image")

    monkeypatch.setattr(enc_mod, "LocalEncoder", boom)
    assert get_encoder(Settings(embedding_mode="local")) is None


# --- singletons (E-44) -------------------------------------------------------


def test_the_encoder_is_built_once_per_process(monkeypatch):
    built = []

    def factory(model_id):
        built.append(model_id)
        return FakeEncoder()

    monkeypatch.setattr(enc_mod, "LocalEncoder", factory)
    settings = Settings(embedding_mode="local")
    first = get_encoder(settings)
    second = get_encoder(settings)
    # Streamlit re-runs the whole script per interaction; rebuilding here would
    # reload gigabytes on every click.
    assert first is second
    assert len(built) == 1


def test_the_reranker_is_built_once_per_process(monkeypatch):
    built = []
    monkeypatch.setattr(
        rr_mod, "LocalReranker", lambda model_id: built.append(model_id) or FakeReranker()
    )
    settings = Settings(rerank_mode="local")
    assert get_reranker(settings) is get_reranker(settings)
    assert len(built) == 1


# --- warm-up (E-43) ----------------------------------------------------------


def test_warm_up_exercises_both_models_before_any_question(monkeypatch):
    fake_encoder, fake_reranker = FakeEncoder(), FakeReranker()
    monkeypatch.setattr(enc_mod, "LocalEncoder", lambda model_id: fake_encoder)
    monkeypatch.setattr(rr_mod, "LocalReranker", lambda model_id: fake_reranker)

    result = warm_up(Settings(embedding_mode="local", rerank_mode="local"))
    assert result.encoder_ready and result.reranker_ready
    # A cold query embed costs ~2.0s against ~0.06s warm on the target machine; the
    # point of warm-up is that a user never pays that.
    assert fake_encoder.calls == 1
    assert fake_reranker.calls == 1
    assert "fake/encoder" in result.summary


def test_warm_up_reports_what_is_missing_instead_of_failing(monkeypatch):
    monkeypatch.setattr(
        enc_mod, "LocalEncoder", lambda model_id: (_ for _ in ()).throw(RuntimeError("oom"))
    )
    monkeypatch.setattr(
        rr_mod, "LocalReranker", lambda model_id: (_ for _ in ()).throw(RuntimeError("oom"))
    )
    result = warm_up(Settings(embedding_mode="local", rerank_mode="local"))
    assert not result.encoder_ready
    assert not result.reranker_ready
    assert "BM25 only" in result.summary


# --- the real models, opt-in -------------------------------------------------


@pytest.mark.models
def test_real_models_load_and_agree_with_the_manifest():
    settings = Settings()
    encoder = get_encoder(settings)
    assert encoder is not None
    vectors = encoder.encode(["exit load", "expense ratio"])
    assert vectors.shape[0] == 2
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)

    reranker = get_reranker(settings)
    assert reranker is not None
    scores = reranker.score(
        "What is the exit load?",
        [
            "An Exit Load of 1.00% is payable if Units are redeemed within 1 year.",
            "The scheme is benchmarked against NIFTY 500 TRI.",
        ],
    )
    # The whole point of a cross-encoder: the on-topic passage must win clearly.
    assert scores[0] > scores[1]


# --- vector store ------------------------------------------------------------


def _index(vectors):
    """A store with whichever backend this platform can actually run."""
    from app.embeddings.vectorstore import build_index

    return build_index(vectors)


def test_the_store_filters_inside_the_search_not_after_it():
    # 02 section 1.2 makes metadata the primary discriminator. Post-filtering a
    # global top-k can return nothing when the best global matches all belong to
    # other schemes, turning an answerable question into an abstain.
    from app.embeddings.vectorstore import VectorStore, build_index

    vectors = np.eye(6, dtype=np.float32)
    store = VectorStore(vectors, build_index(vectors))
    query = vectors[5]
    assert store.search(query, k=3)[0].index == 5
    # Row 5 is the best match globally, and excluded by the filter.
    hits = store.search(query, k=3, allowed=[0, 1, 2])
    assert {h.index for h in hits} <= {0, 1, 2}


def test_an_empty_filter_returns_nothing_rather_than_widening():
    from app.embeddings.vectorstore import VectorStore, build_index

    vectors = np.eye(4, dtype=np.float32)
    store = VectorStore(vectors, build_index(vectors))
    assert store.search(vectors[0], k=3, allowed=[]) == []


def test_faiss_and_numpy_backends_agree():
    from app.embeddings.vectorstore import VectorStore, build_index, faiss_is_safe_here

    if not faiss_is_safe_here():
        pytest.skip("faiss is not used on this platform; NumPy is the only backend")

    rng = np.random.default_rng(0)
    vectors = rng.random((20, 8), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = vectors[3]
    faiss_hits = VectorStore(vectors, build_index(vectors)).search(
        query, k=5, allowed=list(range(10))
    )
    numpy_hits = VectorStore(vectors, None).search(query, k=5, allowed=list(range(10)))
    assert [h.index for h in faiss_hits] == [h.index for h in numpy_hits]
    assert store_backends(vectors) == ("faiss", "numpy")


def store_backends(vectors):
    from app.embeddings.vectorstore import VectorStore, build_index

    return (
        VectorStore(vectors, build_index(vectors)).backend,
        VectorStore(vectors, None).backend,
    )


def test_a_stale_index_file_is_rebuilt_rather_than_used(tmp_path):
    from app.embeddings.vectorstore import build_index, faiss_is_safe_here, load_store, save_index

    if not faiss_is_safe_here():
        pytest.skip("faiss is not used on this platform; there is no index file")
    import faiss

    stale = build_index(np.eye(3, dtype=np.float32))
    save_index(stale, tmp_path)
    # The snapshot moved on; the index on disk is from a different run.
    store = load_store(np.eye(5, dtype=np.float32), tmp_path)
    assert store.size == 5
    assert faiss.read_index(str(tmp_path / "index.faiss")).ntotal == 3


def test_faiss_is_never_imported_before_torch():
    # Both wheels statically link their own OpenMP. faiss-then-torch segfaults when a
    # model loads; torch-then-faiss aborts inside faiss search with OMP Error #15.
    # Where faiss is used at all, torch must arrive first.
    import sys

    from app.embeddings.vectorstore import _faiss, faiss_is_safe_here

    if not faiss_is_safe_here():
        pytest.skip("faiss is not used on this platform")
    _faiss()
    assert "torch" in sys.modules, "faiss must not be imported before torch"
