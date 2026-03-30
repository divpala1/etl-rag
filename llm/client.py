"""
The top-level RAG client that wires together every component:

    Retriever  →  prompts  →  OllamaAdapter  →  response

This is the single entry point for the rest of your application (e.g. a CLI,
FastAPI endpoint, or Gradio UI). All lower-level details are hidden here.

Usage
-----
    from client import RAGClient
    from retriever import Retriever
    from providers.ollama_adapter import OllamaAdapter

    client = RAGClient(
        retriever=retriever,       # fully built Retriever instance
        adapter=OllamaAdapter(),   # OllamaAdapter pointed at your model
        top_k=5,                   # how many chunks to retrieve per query
        stream=False,              # True → generator, False → full string
    )

    # Non-streaming
    answer = client.query("What is the installation process?")
    print(answer)

    # Streaming
    client_stream = RAGClient(..., stream=True)
    for token in client_stream.query("Explain the overview."):
        print(token, end="", flush=True)
"""

from typing import Generator, Union

from prompts import build_system_prompt, build_user_prompt, format_context
from providers.ollama_adapter import OllamaAdapter
from retrieval.retriever import Retriever


class RAGClient:
    """
    Orchestrates the full RAG pipeline for a single query:
        1. Retrieve relevant chunks via Retriever.
        2. Format chunks into a labelled context block.
        3. Build the system + user prompts.
        4. Call the LLM adapter and return the response.

    Parameters
    ----------
    retriever : Retriever
        A fully initialised Retriever (with VectorStore + BM25Store + Embedder
        already loaded/built). The retriever's mode and alpha are set on it
        directly; use retriever.set_mode() to change them at any time.
    adapter : OllamaAdapter
        Configured LLM adapter. Swap this out for a different provider adapter
        without touching any other code.
    top_k : int
        Number of chunks to retrieve per query.
    stream : bool
        Default streaming preference. Can be overridden per call in query().
    """

    def __init__(
        self,
        retriever: Retriever,
        adapter: OllamaAdapter,
        top_k: int = 5,
        stream: bool = False,
    ):
        self.retriever = retriever
        self.adapter   = adapter
        self.top_k     = top_k
        self.stream    = stream

        print(
            f"[RAGClient] Ready | top_k={self.top_k} | "
            f"stream={self.stream} | model={self.adapter.model}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        stream: bool | None = None,
        top_k:  int  | None = None,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Run the full RAG pipeline for a single question.

        Parameters
        ----------
        question : str
            The user's natural-language question.
        stream : bool | None
            Override the instance-level stream setting for this call only.
            If None, falls back to self.stream.
        top_k : int | None
            Override the instance-level top_k for this call only.
            If None, falls back to self.top_k.

        Returns
        -------
        str
            The LLM's full answer (when streaming is off).
        Generator[str, None, None]
            A token-by-token generator (when streaming is on).
        """
        use_stream = self.stream if stream is None else stream
        use_top_k  = self.top_k  if top_k  is None else top_k

        # Step 1 — Retrieve
        retrieved = self.retriever.retrieve(question, k=use_top_k)
        # Each item in `retrieved` is {"chunk": {...}, "score": float, ...}
        chunks = [item["chunk"] for item in retrieved]

        # Step 2 — Format context
        context = format_context(chunks)

        # Step 3 — Build prompts
        system_prompt = build_system_prompt()
        user_prompt   = build_user_prompt(question, context)

        # Step 4 — Call LLM
        return self.adapter.complete(system_prompt, user_prompt, stream=use_stream)

    def query_with_sources(
        self,
        question: str,
        stream: bool | None = None,
        top_k:  int  | None = None,
    ) -> dict:
        """
        Like query(), but also returns the retrieved chunks alongside the answer.

        Useful for debugging, building a citations UI, or logging which
        sections influenced the response.

        Returns
        -------
        dict with keys:
            "answer"   : str | Generator  — the LLM response
            "sources"  : List[Dict]       — the raw retrieved chunk dicts
            "context"  : str              — the formatted context block sent to LLM
        """
        use_stream = self.stream if stream is None else stream
        use_top_k  = self.top_k  if top_k  is None else top_k

        retrieved = self.retriever.retrieve(question, k=use_top_k)
        chunks    = [item["chunk"] for item in retrieved]
        context   = format_context(chunks)

        system_prompt = build_system_prompt()
        user_prompt   = build_user_prompt(question, context)

        answer = self.adapter.complete(system_prompt, user_prompt, stream=use_stream)

        return {
            "answer":  answer,
            "sources": chunks,
            "context": context,
        }
        