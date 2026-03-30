"""
Provides a unified, configurable retrieval interface over a VectorStore (dense)
and a BM25Store (sparse), supporting three modes:

    "dense"   — cosine similarity via FAISS only
    "sparse"  — BM25 keyword matching only
    "hybrid"  — weighted sum of normalised dense + sparse scores
                score = alpha * dense_score + (1 - alpha) * bm25_score
                alpha=1.0 → pure dense, alpha=0.0 → pure sparse

Usage
-----
    retriever = Retriever(
        vector_store=vs,
        bm25_store=bm25,
        embedder=embedder,
        mode="hybrid",      # "dense" | "sparse" | "hybrid"
        alpha=0.6,          # weight for dense score in hybrid mode
    )
    results = retriever.retrieve("What is the installation process?", k=5)

Each result is a dict:
    {
        "chunk":        <original chunk dict from chunker>,
        "score":        <final combined score (float)>,
        "dense_score":  <raw dense score or None>,
        "sparse_score": <raw sparse score or None>,
    }
"""

from typing import Dict, List, Literal

import numpy as np

from .bm25_store import BM25Store
from .embedder import Embedder
from .vector_store import VectorStore
from config.constants import DEFAULT_RETRIEVAL_MODE, HYBRID_ALPHA

# Valid retrieval modes
RetrievalMode = Literal["dense", "sparse", "hybrid"]


def _min_max_normalise(scores: List[float]) -> List[float]:
    """
    Scale a list of scores to [0, 1].

    When all scores are equal (e.g. all zeros) returns a list of zeros
    to avoid division by zero.
    """
    arr = np.array(scores, dtype=np.float64)
    min_val, max_val = arr.min(), arr.max()
    if max_val == min_val:
        return [0.0] * len(scores)
    return ((arr - min_val) / (max_val - min_val)).tolist()


class Retriever:
    """
    Configurable retriever that supports dense, sparse, and hybrid search.

    Parameters
    ----------
    vector_store : VectorStore
        Loaded/built FAISS-backed dense index.
    bm25_store : BM25Store
        Loaded/built BM25 sparse index.
    embedder : Embedder
        Embedder instance used to encode the query for dense retrieval.
    mode : str
        Retrieval strategy — "dense", "sparse", or "hybrid".
    alpha : float
        Hybrid blending weight for the dense score (0.0 – 1.0).
        Ignored in non-hybrid modes.
    """

    VALID_MODES = ("dense", "sparse", "hybrid")

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        embedder: Embedder,
        mode: RetrievalMode = DEFAULT_RETRIEVAL_MODE,
        alpha: float = HYBRID_ALPHA,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Choose from: {self.VALID_MODES}"
            )
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0.0, 1.0].")

        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.embedder = embedder
        self.mode = mode
        self.alpha = alpha

        print(
            f"[Retriever] Mode: {self.mode}"
            + (f" | alpha={self.alpha}" if self.mode == "hybrid" else "")
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Parameters
        ----------
        query : str
            Natural-language question or query string.
        k : int
            Number of chunks to return.

        Returns
        -------
        List[Dict]
            Each dict contains: chunk, score, dense_score, sparse_score.
            Sorted by score descending.
        """
        if self.mode == "dense":
            return self._dense_retrieve(query, k)
        elif self.mode == "sparse":
            return self._sparse_retrieve(query, k)
        else:
            return self._hybrid_retrieve(query, k)

    def set_mode(self, mode: RetrievalMode, alpha: float | None = None) -> None:
        """
        Change retrieval mode (and optionally alpha) at runtime.

        Parameters
        ----------
        mode : str
            New retrieval mode.
        alpha : float | None
            New alpha value. If None, keeps the existing alpha.
        """
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Choose from: {self.VALID_MODES}")
        self.mode = mode
        if alpha is not None:
            if not (0.0 <= alpha <= 1.0):
                raise ValueError("alpha must be in [0.0, 1.0].")
            self.alpha = alpha
        print(
            f"[Retriever] Mode updated → {self.mode}"
            + (f" | alpha={self.alpha}" if self.mode == "hybrid" else "")
        )

    # ------------------------------------------------------------------
    # Private retrieval strategies
    # ------------------------------------------------------------------

    def _dense_retrieve(self, query: str, k: int) -> List[Dict]:
        """Embed the query and return top-k by cosine similarity."""
        query_vec = self.embedder.embed(query)
        raw = self.vector_store.search(query_vec, k=k)

        return [
            {
                "chunk": chunk,
                "score": score,
                "dense_score": score,
                "sparse_score": None,
            }
            for chunk, score in raw
        ]

    def _sparse_retrieve(self, query: str, k: int) -> List[Dict]:
        """Return top-k by BM25 score."""
        raw = self.bm25_store.search(query, k=k)

        return [
            {
                "chunk": chunk,
                "score": score,
                "dense_score": None,
                "sparse_score": score,
            }
            for chunk, score in raw
        ]

    def _hybrid_retrieve(self, query: str, k: int) -> List[Dict]:
        """
        Combine dense and sparse scores using a weighted sum.

        Strategy
        --------
        1. Collect ALL chunk scores from both indices (not just top-k).
        2. Min-max normalise each score list to [0, 1] independently.
        3. Blend: final = alpha * dense + (1 - alpha) * sparse
        4. Return top-k by final score.

        Using all chunks (not just top-k) before blending ensures we don't
        prematurely discard items that rank low on one signal but high on
        the other.
        """
        # --- Dense scores for ALL chunks via batch search ---
        query_vec = self.embedder.embed(query)
        total = self.vector_store._index.ntotal
        # Retrieve all to get global dense scores
        all_dense_raw = self.vector_store.search(query_vec, k=total)
        # Build lookup: section_id → dense_score
        dense_lookup = {
            chunk["section_id"]: score for chunk, score in all_dense_raw
        }

        # --- BM25 scores for ALL chunks ---
        all_bm25_scores = self.bm25_store.get_scores(query)  # aligned with chunk order
        bm25_chunks = self.bm25_store._chunks

        # --- Normalise ---
        dense_values = [dense_lookup.get(c["section_id"], 0.0) for c in bm25_chunks]
        norm_dense = _min_max_normalise(dense_values)
        norm_sparse = _min_max_normalise(all_bm25_scores)

        # --- Blend & rank ---
        combined = []
        for i, chunk in enumerate(bm25_chunks):
            final_score = self.alpha * norm_dense[i] + (1 - self.alpha) * norm_sparse[i]
            combined.append(
                {
                    "chunk": chunk,
                    "score": final_score,
                    "dense_score": norm_dense[i],
                    "sparse_score": norm_sparse[i],
                }
            )

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:k]
    