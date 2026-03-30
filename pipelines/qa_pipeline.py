"""
Retrieval-Augmented Generation pipeline for answering questions from the
ETL documentation.

Flow
----
    query → Retriever (hybrid) → format_context → build_prompts → LLM → answer

The pipeline is intentionally thin — all heavy lifting lives in the
components it delegates to (Retriever, prompts, OllamaAdapter).

Usage
-----
    pipeline = QAPipeline(retriever, adapter, top_k=5, stream=True)
    answer   = pipeline.run("What is the max cache size for Dragonfly?")
"""

from typing import Dict, Generator, Union

from llm.prompts import build_system_prompt, build_user_prompt, format_context
from llm.providers.ollama_adapter import OllamaAdapter
from retrieval.retriever import Retriever


class QAPipeline:
    """
    Answers user questions by retrieving relevant doc chunks and prompting the LLM.

    Parameters
    ----------
    retriever : Retriever
        Fully initialised retriever (VectorStore + BM25 + Embedder loaded).
    adapter : OllamaAdapter
        LLM adapter for generation.
    top_k : int
        Number of chunks to retrieve per query.
    stream : bool
        Whether to stream the LLM response token-by-token.
    """

    def __init__(
        self,
        retriever: Retriever,
        adapter: OllamaAdapter,
        top_k: int = 5,
        stream: bool = True,
    ):
        self.retriever = retriever
        self.adapter   = adapter
        self.top_k     = top_k
        self.stream    = stream

    def run(
        self,
        query: str,
        stream: bool | None = None,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Execute the QA pipeline for a user query.

        Parameters
        ----------
        query : str
            The user's question.
        stream : bool | None
            Per-call stream override. Falls back to self.stream if None.

        Returns
        -------
        str | Generator
            Full answer string, or a token generator if streaming.
        """
        use_stream = self.stream if stream is None else stream

        # Step 1: Retrieve relevant chunks
        retrieved = self.retriever.retrieve(query, k=self.top_k)
        chunks    = [item["chunk"] for item in retrieved]

        # Step 2: Format retrieved chunks into a context block
        context = format_context(chunks)

        # Step 3: Build prompts and call LLM
        system_prompt = build_system_prompt()
        user_prompt   = build_user_prompt(query, context)

        return self.adapter.complete(system_prompt, user_prompt, stream=use_stream)

    def run_with_sources(self, query: str) -> Dict:
        """
        Run the pipeline and also return the source chunks used.

        Useful for debugging or displaying citations in a UI.

        Returns
        -------
        dict
            Keys: "answer" (str), "sources" (list of chunk dicts), "context" (str)
        """
        retrieved = self.retriever.retrieve(query, k=self.top_k)
        chunks    = [item["chunk"] for item in retrieved]
        context   = format_context(chunks)

        system_prompt = build_system_prompt()
        user_prompt   = build_user_prompt(query, context)
        answer        = self.adapter.complete(system_prompt, user_prompt, stream=False)

        return {"answer": answer, "sources": chunks, "context": context}
    