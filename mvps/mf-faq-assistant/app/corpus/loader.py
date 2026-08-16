"""Loading the committed corpus snapshot, and refusing to use a broken one.

The app never fetches a web page. A snapshot built offline by `scripts/ingest.py`
ships with the repo, and this module reads it, checks it, and hands it to retrieval.

Checking rather than trusting matters most for the vectors. Vectors written by one
embedding model and queried with another produce plausible-looking cosine scores and
silently random retrieval: every call succeeds, nothing raises, and the only symptom
is that answers are subtly wrong. So a mismatch **disables dense retrieval loudly**
and leaves BM25 running, which is a working app rather than a broken one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.exceptions import CorpusError
from app.core.logging import get_logger
from app.embeddings.vectorstore import VectorStore, load_store
from app.models.schemas import Chunk, Manifest, Publisher, SourceDoc

logger = get_logger(__name__)

SNAPSHOT_FILE = "snapshot.json"
MANIFEST_FILE = "manifest.json"
VECTORS_FILE = "vectors.f16.npy"


@dataclass(slots=True)
class Corpus:
    """A loaded snapshot: documents, chunks, and optionally their vectors."""

    docs: dict[str, SourceDoc]
    chunks: list[Chunk]
    manifest: Manifest
    vectors: np.ndarray | None = None
    store: VectorStore | None = None
    dense_disabled_reason: str | None = None
    _by_id: dict[str, Chunk] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Index chunks by id, which is how a citation is resolved."""
        self._by_id = {chunk.chunk_id: chunk for chunk in self.chunks}

    @property
    def dense_available(self) -> bool:
        """Whether vectors may be used for this snapshot."""
        return self.vectors is not None and self.dense_disabled_reason is None

    def chunk(self, chunk_id: str) -> Chunk | None:
        """Look up one chunk by id."""
        return self._by_id.get(chunk_id)

    def doc_of(self, chunk: Chunk) -> SourceDoc:
        """The document a chunk came from."""
        return self.docs[chunk.doc_id]

    def publisher_map(self) -> dict[str, Publisher]:
        """`doc_id -> publisher`, the lookup G-8 needs."""
        return {doc_id: doc.publisher for doc_id, doc in self.docs.items()}

    def index_of(self, chunk_id: str) -> int | None:
        """Row of `vectors` for a chunk, or None when it has no vector."""
        for index, chunk in enumerate(self.chunks):
            if chunk.chunk_id == chunk_id:
                return index
        return None


def load_corpus(corpus_dir: str | Path, expected_embedding_model: str | None = None) -> Corpus:
    """Read and validate the snapshot in `corpus_dir`.

    Args:
        corpus_dir: Directory holding the snapshot, manifest, and vectors.
        expected_embedding_model: The model id the app is configured to embed
            queries with. When it differs from the one the vectors were built with,
            dense retrieval is disabled rather than silently comparing incomparable
            vectors.

    Raises:
        CorpusError: The snapshot or manifest is missing or unreadable. This is a
            startup failure with a setup screen behind it, not something to
            discover on the first question.
    """
    directory = Path(corpus_dir)
    snapshot_path = directory / SNAPSHOT_FILE
    manifest_path = directory / MANIFEST_FILE

    if not snapshot_path.exists() or not manifest_path.exists():
        raise CorpusError(
            f"No corpus snapshot in {directory}/. Build one with: python scripts/ingest.py"
        )

    try:
        payload = json.loads(snapshot_path.read_text())
        manifest = Manifest.model_validate_json(manifest_path.read_text())
        docs = {d["doc_id"]: SourceDoc.model_validate(d) for d in payload["documents"]}
        chunks = [Chunk.model_validate(c) for c in payload["chunks"]]
    except Exception as exc:  # a corrupt snapshot is a setup problem, not a bug
        raise CorpusError(f"Corpus in {directory}/ is unreadable: {exc}") from exc

    if manifest.n_chunks != len(chunks) or manifest.n_docs != len(docs):
        raise CorpusError(
            f"Manifest disagrees with the snapshot: manifest says {manifest.n_docs} docs / "
            f"{manifest.n_chunks} chunks, file has {len(docs)} / {len(chunks)}. Rebuild it."
        )

    vectors, reason = _load_vectors(directory, manifest, len(chunks), expected_embedding_model)
    store = load_store(vectors, directory) if vectors is not None and not reason else None
    corpus = Corpus(
        docs=docs,
        chunks=chunks,
        manifest=manifest,
        vectors=vectors,
        store=store,
        dense_disabled_reason=reason,
    )
    if reason:
        logger.error("Dense retrieval disabled: %s. Falling back to BM25 only.", reason)
    else:
        logger.info(
            "Corpus loaded: %d documents, %d chunks, dense=%s",
            len(docs),
            len(chunks),
            store.backend if store else "off",
        )
    return corpus


def _load_vectors(
    directory: Path, manifest: Manifest, n_chunks: int, expected_model: str | None
) -> tuple[np.ndarray | None, str | None]:
    """Load the vector array, or explain why it must not be used.

    Every return path here is deliberate: a missing file is normal (a BM25-only
    snapshot is a working corpus), while a *present but mismatched* file is the
    dangerous case, because using it would fail silently.
    """
    path = directory / VECTORS_FILE
    if not path.exists():
        return None, None

    if expected_model and manifest.embedding_model_id != expected_model:
        return None, (
            f"vectors were built with {manifest.embedding_model_id!r} but the app is "
            f"configured for {expected_model!r}"
        )

    try:
        vectors = np.load(path)
    except Exception as exc:  # noqa: BLE001 -- a bad array must not take the app down
        return None, f"vectors file could not be read: {exc}"

    if vectors.ndim != 2 or vectors.shape[0] != n_chunks:
        return None, (
            f"vectors shape {vectors.shape} does not match {n_chunks} chunks -- "
            "the snapshot and the vectors were built from different runs"
        )
    if manifest.embedding_dim and vectors.shape[1] != manifest.embedding_dim:
        return None, (
            f"vector width {vectors.shape[1]} does not match the manifest's "
            f"{manifest.embedding_dim}"
        )
    return vectors.astype(np.float32), None
