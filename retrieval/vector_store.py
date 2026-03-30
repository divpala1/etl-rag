"""
Manages a FAISS index for dense vector similarity search.

Features
--------
- Inner-product index (cosine similarity when vectors are L2-normalised)
- Parallel metadata store keyed by FAISS integer ID
- Persist to / restore from disk (index + metadata saved separately)

Usage
-----
    store = VectorStore(dim=768)
    store.add(vectors, chunks)          # numpy array + list of chunk dicts
    results = store.search(query_vec, k=5)
    store.save("my_index")              # writes my_index.faiss + my_index.meta
    store = VectorStore.load("my_index")
    
Personal Notes
--------------
- FlatIP is chosen since the dataset is small and we can afford exact search. For larger datasets though, we should use HNSW or IVF indices for sub-linear search.
- L2 Normalisation is done to convert the inner product into cosine similarity, which is more useful w.r.t semantic similarity.
"""

import pickle

import faiss
import numpy as np
from typing import Dict, List, Tuple

from config.constants import FAISS_INDEX_PATH

class VectorStore:
    """
    Thin wrapper around a FAISS flat inner-product index.

    Parameters
    ----------
    dim : int
        Dimensionality of the embedding vectors.
    """

    def __init__(self, dim: int):
        self.dim = dim
        # IndexFlatIP = exact inner-product search.
        # Vectors are L2-normalised before insertion so IP == cosine similarity.
        self._index = faiss.IndexFlatIP(dim)
        # Maps FAISS integer ID → original chunk dict
        self._metadata: Dict[int, Dict] = {}

    # ------------------------------------------------------------------
    # Normalisation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        """L2-normalise each row so that inner product equals cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero for zero vectors
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add(self, vectors: np.ndarray, chunks: List[Dict]) -> None:
        """
        Add embedding vectors and their corresponding chunk metadata.

        Parameters
        ----------
        vectors : np.ndarray
            Shape (n, dim) float32 array of embeddings.
        chunks : List[Dict]
            List of chunk dicts returned by chunker.chunk_document().
            Must have the same length as `vectors`.
        """
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks must have the same length.")

        normalised = self._normalise(vectors)

        # FAISS assigns sequential integer IDs starting from current index size
        start_id = self._index.ntotal
        self._index.add(normalised)

        for i, chunk in enumerate(chunks):
            self._metadata[start_id + i] = chunk

        print(f"[VectorStore] Added {len(chunks)} vectors. Total: {self._index.ntotal}")

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Find the top-k most similar chunks to a query vector.

        Parameters
        ----------
        query_vector : np.ndarray
            1-D float32 array of shape (dim,).
        k : int
            Number of results to return.

        Returns
        -------
        List[Tuple[Dict, float]]
            List of (chunk_dict, score) tuples, sorted by score descending.
        """
        if self._index.ntotal == 0:
            return []

        # Normalise and reshape to (1, dim) for FAISS
        query_norm = self._normalise(query_vector.reshape(1, -1))
        scores, ids = self._index.search(query_norm, k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                # FAISS returns -1 when fewer than k results exist
                continue
            results.append((self._metadata[idx], float(score)))

        return results  # already sorted by FAISS (highest score first)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path_prefix: str = FAISS_INDEX_PATH) -> None:
        """
        Save the FAISS index and metadata to disk.

        Creates two files:
            <path_prefix>.faiss  — the binary FAISS index
            <path_prefix>.meta   — pickled metadata dict

        Parameters
        ----------
        path_prefix : str
            File path without extension (e.g. "data/my_index").
        """
        faiss.write_index(self._index, f"{path_prefix}.faiss")
        with open(f"{path_prefix}.meta", "wb") as f:
            pickle.dump({"dim": self.dim, "metadata": self._metadata}, f)
        print(f"[VectorStore] Saved to {path_prefix}.faiss / .meta")

    @classmethod
    def load(cls, path_prefix: str = FAISS_INDEX_PATH) -> "VectorStore":
        """
        Load a previously saved VectorStore from disk.

        Parameters
        ----------
        path_prefix : str
            Same prefix used during save() (without extension).

        Returns
        -------
        VectorStore
            A fully restored VectorStore instance.
        """
        index = faiss.read_index(f"{path_prefix}.faiss")
        with open(f"{path_prefix}.meta", "rb") as f:
            saved = pickle.load(f)

        store = cls(dim=saved["dim"])
        store._index = index
        store._metadata = saved["metadata"]
        print(f"[VectorStore] Loaded {index.ntotal} vectors from {path_prefix}.*")
        return store
    