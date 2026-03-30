"""
Manages a BM25 sparse retrieval index over the document chunks.

BM25 (Best Match 25) is a classical TF-IDF-style ranking function that scores
documents by term frequency and inverse document frequency with length
normalisation. It complements dense vector search by capturing exact keyword
matches that semantic embeddings sometimes miss.

Library used: `rank_bm25` — lightweight, no external dependencies.

Usage
-----
    store = BM25Store()
    store.build(chunks)                     # index a list of chunk dicts
    results = store.search("query text", k=5)
    store.save("data/bm25")                 # saves data/bm25.bm25
    store = BM25Store.load("data/bm25")
"""

import pickle
import re
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from config.constants import BM25_INDEX_PATH


def _tokenise(text: str) -> List[str]:
    """
    Simple whitespace + punctuation tokeniser.

    Lowercases the text and splits on non-alphanumeric characters.
    Filters out empty tokens.
    
    E.g. "Installation guide: Follow these steps!" → ["installation", "guide", "follow", "these", "steps"]
    """
    return [tok for tok in re.split(r"[^a-zA-Z0-9]+", text.lower()) if tok]


class BM25Store:
    """
    Wraps a BM25Okapi index with chunk metadata and persistence helpers.
    """

    def __init__(self):
        self._bm25: BM25Okapi | None = None
        self._chunks: List[Dict] = []  # parallel list to BM25's internal corpus

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build(self, chunks: List[Dict]) -> None:
        """
        Build (or rebuild) the BM25 index from a list of chunk dicts.

        Parameters
        ----------
        chunks : List[Dict]
            Chunk dicts from chunker.chunk_document(). Each must have a "text"
            key containing the full section text to index.
        """
        self._chunks = chunks
        tokenised_corpus = [_tokenise(chunk["text"]) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenised_corpus)
        print(f"[BM25Store] Built index over {len(chunks)} chunks.")

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Return the top-k chunks ranked by BM25 score for `query`.

        Parameters
        ----------
        query : str
            Natural-language query string.
        k : int
            Number of results to return.

        Returns
        -------
        List[Tuple[Dict, float]]
            List of (chunk_dict, bm25_score) sorted by score descending.
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index is not built yet. Call build() first.")

        query_tokens = _tokenise(query)
        scores = self._bm25.get_scores(query_tokens)

        # Pair each chunk with its score and sort
        scored = sorted(
            zip(self._chunks, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return scored[:k]

    def get_scores(self, query: str) -> List[float]:
        """
        Return raw BM25 scores for all chunks (used by hybrid retriever).

        Parameters
        ----------
        query : str
            Query string.

        Returns
        -------
        List[float]
            Scores aligned with the internal chunk order.
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index is not built yet. Call build() first.")
        return list(self._bm25.get_scores(_tokenise(query)))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path_prefix: str = BM25_INDEX_PATH) -> None:
        """
        Pickle the BM25 index and metadata to disk.

        Creates: <path_prefix>.bm25

        Parameters
        ----------
        path_prefix : str
            File path without extension (e.g. "data/bm25_index").
        """
        payload = {"bm25": self._bm25, "chunks": self._chunks}
        with open(f"{path_prefix}.bm25", "wb") as f:
            pickle.dump(payload, f)
        print(f"[BM25Store] Saved to {path_prefix}.bm25")

    @classmethod
    def load(cls, path_prefix: str = BM25_INDEX_PATH) -> "BM25Store":
        """
        Load a previously saved BM25Store from disk.

        Parameters
        ----------
        path_prefix : str
            Same prefix used during save() (without extension).

        Returns
        -------
        BM25Store
            A fully restored BM25Store instance.
        """
        with open(f"{path_prefix}.bm25", "rb") as f:
            payload = pickle.load(f)

        store = cls()
        store._bm25 = payload["bm25"]
        store._chunks = payload["chunks"]
        print(f"[BM25Store] Loaded index with {len(store._chunks)} chunks.")
        return store
    