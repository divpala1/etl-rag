"""
Generates text embeddings via a locally running Ollama instance.

Supported embedding models (pull them with `ollama pull <model>`):
    - nomic-embed-text      : Fast, 768-dim, great general-purpose model
    - mxbai-embed-large     : Higher quality, 1024-dim, slower
    - qwen (same as LLM)    : Reuses the Qwen model; convenient but not optimised
                              for embeddings

Usage
-----
    embedder = Embedder(model="nomic-embed-text")
    vector   = embedder.embed("Some text here")
    matrix   = embedder.embed_batch(["Text 1", "Text 2"])
"""

import numpy as np
import requests
from typing import List

from config.constants import EMBED_MODEL, OLLAMA_BASE_URL

# ---------------------------------------------------------------------------
# Supported model aliases
# ---------------------------------------------------------------------------
SUPPORTED_MODELS = {
    "nomic-embed-text": "nomic-embed-text",
    "mxbai-embed-large": "mxbai-embed-large",
    "qwen": "qwen3:latest",          # adjust tag if you pulled a different one
}

class Embedder:
    """
    Wraps Ollama's embedding endpoint to produce numpy float32 vectors.

    Parameters
    ----------
    model : str
        One of the keys in SUPPORTED_MODELS or a raw Ollama model tag.
    ollama_url : str
        Base URL of the Ollama server (default: localhost:11434).
    """

    def __init__(
        self,
        model: str = EMBED_MODEL,
        ollama_url: str = OLLAMA_BASE_URL,
    ):
        # Resolve friendly alias to actual Ollama model tag
        self.model = SUPPORTED_MODELS.get(model, model)
        self.url = f"{ollama_url}/api/embeddings"
        print(f"[Embedder] Using model: {self.model}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request_embedding(self, text: str) -> List[float]:
        """Send a single embedding request to Ollama and return the raw vector."""
        payload = {"model": self.model, "prompt": text}
        response = requests.post(self.url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()["embedding"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a single string.

        Parameters
        ----------
        text : str
            The text to embed.

        Returns
        -------
        np.ndarray
            1-D float32 array of shape (dim,).
        """
        vector = self._request_embedding(text)
        return np.array(vector, dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of strings sequentially.

        Ollama's embedding endpoint processes one text at a time, so this
        loops internally. For large corpora consider async batching.

        Parameters
        ----------
        texts : List[str]
            Texts to embed.

        Returns
        -------
        np.ndarray
            2-D float32 array of shape (len(texts), dim).
        """
        vectors = []
        for i, text in enumerate(texts):
            print(f"[Embedder] Embedding chunk {i + 1}/{len(texts)}...", end="\r")
            vectors.append(self._request_embedding(text))
        print()  # newline after progress output
        return np.array(vectors, dtype=np.float32)
    