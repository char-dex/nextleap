"""A local FAISS index over the corpus vectors.

The index is `IndexFlatIP` wrapped in an `IndexIDMap2`: exact inner-product search
over L2-normalised vectors, which is cosine similarity, with stable ids so a result
maps back to a chunk after any rebuild.

**Flat, not IVF or HNSW.** Those exist to avoid scanning everything, and this corpus
is a few hundred chunks: an exhaustive scan is exact and takes microseconds, while an
approximate index would trade correctness for a speed-up too small to observe. On a
corpus this size the honest choice is the exact one.

**Filtering happens inside the search, not after it.** `02` §1.2 makes metadata the
primary discriminator -- scheme and fact type are a hard filter, and ranking only
orders what survives. FAISS supports that directly through `IDSelectorBatch`, so the
architecture is preserved rather than approximated by over-fetching and trimming.
That distinction matters: post-filtering can return nothing when the top-k global
matches all belong to other schemes, which turns a good question into an abstain.
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

INDEX_FILE = "index.faiss"


def faiss_is_safe_here() -> bool:
    """Whether faiss and torch can share this process.

    They cannot on macOS. Both wheels statically link their own copy of
    `libomp.dylib`, and loading the second one produces, depending on the order:

        faiss first, then torch   -> the process segfaults when the model loads
        torch first, then faiss   -> `OMP Error #15` and an abort inside faiss search

    Both were reproduced on the target machine. LLVM's own advice for the second is
    `KMP_DUPLICATE_LIB_OK=TRUE`, described in its message as "unsafe, unsupported,
    undocumented" and able to "silently produce incorrect results" -- which is not a
    trade an app whose whole purpose is correct numbers can make.

    On Linux, which is what the container runs, both link the same system libgomp and
    coexist normally. So faiss is used where it works and the exact NumPy path is used
    where it does not: same cosines, same ranking -- a test asserts the two backends
    return identical results -- with only the persisted index file given up.
    """
    return sys.platform != "darwin"


def _faiss():
    """Import faiss, after torch.

    Order still matters where faiss is used at all: torch arriving second is the
    crashing case.
    """
    with contextlib.suppress(ImportError):
        # torch is optional -- EMBEDDING_MODE=off never loads it -- but when it is
        # present it must arrive first.
        import torch  # noqa: F401

    import faiss

    return faiss


@dataclass(slots=True)
class SearchHit:
    """One vector-search result: the row index into the chunk list, and its score."""

    index: int
    score: float


class VectorStore:
    """Cosine search over chunk vectors, with an optional id filter.

    Falls back to a NumPy matrix product when FAISS is unavailable. The fallback is
    not a lesser implementation at this scale -- it computes the same exact cosines --
    it simply cannot persist an index file.
    """

    def __init__(self, vectors: np.ndarray, index: object | None = None) -> None:
        """Wrap `vectors` (one normalised row per chunk) and an optional FAISS index."""
        self.vectors = vectors.astype(np.float32, copy=False)
        self._index = index

    @property
    def backend(self) -> str:
        """Which implementation is answering searches, for the sidebar and the logs."""
        return "faiss" if self._index is not None else "numpy"

    @property
    def size(self) -> int:
        """How many vectors are in the store."""
        return int(self.vectors.shape[0])

    def search(
        self, query: np.ndarray, k: int, allowed: list[int] | None = None
    ) -> list[SearchHit]:
        """Return the `k` best matches, restricted to `allowed` row indices.

        Args:
            query: One normalised query vector.
            k: How many results to return.
            allowed: Row indices the filter left eligible. `None` means no filter;
                an empty list means the filter excluded everything, which is an
                abstain rather than a reason to widen the search.
        """
        if allowed is not None and not allowed:
            return []
        if self.size == 0:
            return []

        vector = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if self._index is not None:
            return self._search_faiss(vector, k, allowed)
        return self._search_numpy(vector, k, allowed)

    def _search_faiss(
        self, vector: np.ndarray, k: int, allowed: list[int] | None
    ) -> list[SearchHit]:
        faiss = _faiss()

        params = None
        if allowed is not None:
            selector = faiss.IDSelectorBatch(np.asarray(allowed, dtype="int64"))
            params = faiss.SearchParameters()
            params.sel = selector
        limit = min(k, len(allowed) if allowed is not None else self.size)
        scores, ids = self._index.search(vector, limit, params=params)
        return [
            SearchHit(int(i), float(s)) for s, i in zip(scores[0], ids[0], strict=True) if i != -1
        ]

    def _search_numpy(
        self, vector: np.ndarray, k: int, allowed: list[int] | None
    ) -> list[SearchHit]:
        rows = np.asarray(allowed, dtype=int) if allowed is not None else np.arange(self.size)
        scores = self.vectors[rows] @ vector[0]
        order = np.argsort(-scores)[:k]
        return [SearchHit(int(rows[i]), float(scores[i])) for i in order]


def build_index(vectors: np.ndarray) -> object | None:
    """Build a FAISS index over `vectors`, or None when faiss cannot be used here."""
    if not faiss_is_safe_here():
        logger.info(
            "faiss and torch cannot share a process on %s (duplicate OpenMP runtimes); "
            "using the exact NumPy search instead",
            sys.platform,
        )
        return None
    try:
        faiss = _faiss()
    except ImportError:
        logger.info("faiss not installed; dense search will use NumPy")
        return None

    matrix = np.ascontiguousarray(vectors.astype(np.float32))
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(matrix.shape[1]))
    index.add_with_ids(matrix, np.arange(matrix.shape[0], dtype="int64"))
    return index


def save_index(index: object, corpus_dir: str | Path) -> None:
    """Persist a built index next to the snapshot."""
    faiss = _faiss()

    faiss.write_index(index, str(Path(corpus_dir) / INDEX_FILE))


def load_store(vectors: np.ndarray, corpus_dir: str | Path) -> VectorStore:
    """Load the persisted index if it matches `vectors`, else rebuild in memory.

    A stale index file is not trusted: an index whose vector count disagrees with the
    snapshot is exactly the silent-mismatch failure the manifest checks guard against
    everywhere else, so it is rebuilt rather than used.
    """
    path = Path(corpus_dir) / INDEX_FILE
    if path.exists() and faiss_is_safe_here():
        try:
            index = _faiss().read_index(str(path))
            if index.ntotal == vectors.shape[0]:
                return VectorStore(vectors, index)
            logger.error(
                "Ignoring %s: it holds %d vectors, the snapshot has %d. Rebuilding.",
                path.name,
                index.ntotal,
                vectors.shape[0],
            )
        except Exception as exc:  # noqa: BLE001 -- a bad index must not stop startup
            logger.error("Could not read %s (%s); rebuilding in memory", path.name, exc)

    return VectorStore(vectors, build_index(vectors))
