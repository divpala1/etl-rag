"""
Top-level orchestrator for the ETL Configuration Assistant.

Responsibilities
----------------
1. Bootstrap all components on first run (build and persist indexes).
2. On subsequent runs, load persisted indexes from disk.
3. Classify incoming queries and route them to the correct pipeline.
4. Return responses to the caller (CLI, future web UI, tests).

Usage (programmatic)
--------------------
    assistant = ETLAssistant()
    assistant.setup()           # call once before querying
    response  = assistant.ask("Can I use TTL in batch mode?")

Usage (via main.py)
-------------------
    python main.py
"""

import json
import os

from config.constants import (
    BM25_INDEX_PATH,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_STREAM,
    DEFAULT_TOP_K,
    EMBED_MODEL,
    ETL_DOCS_PATH,
    FAISS_INDEX_PATH,
    HYBRID_ALPHA,
    INDEX_DIR,
    INTENT_GENERATE,
    INTENT_QA,
    INTENT_VALIDATE,
    LLM_MODEL,
    LLM_OPTIONS,
    OLLAMA_BASE_URL,
    SCHEMA_FORMAT_PATH,
)
from intent.classifier import IntentClassifier
from pipelines.generate_pipeline import GeneratePipeline
from pipelines.qa_pipeline import QAPipeline
from pipelines.validate_pipeline import ValidatePipeline
from llm.providers.ollama_adapter import OllamaAdapter
from retrieval.bm25_store import BM25Store
from retrieval.chunker import chunk_document
from retrieval.embedder import Embedder
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


class ETLAssistant:
    """
    Orchestrates the full ETL Configuration Assistant pipeline.

    Parameters
    ----------
    stream : bool
        Whether to stream LLM responses by default.
    retrieval_mode : str
        Retrieval mode for QA: "dense", "sparse", or "hybrid".
    top_k : int
        Number of chunks to retrieve per QA query.
    """

    def __init__(
        self,
        stream: bool = DEFAULT_STREAM,
        retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
        top_k: int = DEFAULT_TOP_K,
    ):
        self.stream         = stream
        self.retrieval_mode = retrieval_mode
        self.top_k          = top_k

        # Components — populated by setup()
        self._adapter    = None
        self._classifier = None
        self._qa         = None
        self._generate   = None
        self._validate   = None
        self._ready      = False

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """
        Initialise all components. Must be called before ask().

        On the first run:
            - Chunks etl_docs.txt
            - Embeds all chunks via Ollama
            - Builds FAISS + BM25 indexes and persists them to disk

        On subsequent runs:
            - Loads persisted indexes from disk (fast)
        """
        print("[ETLAssistant] Initialising components...")

        # 1. LLM adapter (shared by all pipelines and the classifier)
        self._adapter = OllamaAdapter(
            model=LLM_MODEL,
            ollama_url=OLLAMA_BASE_URL,
            options=LLM_OPTIONS,
        )

        # 2. Embedder
        embedder = Embedder(model=EMBED_MODEL, ollama_url=OLLAMA_BASE_URL)

        # 3. Load or build indexes
        vector_store, bm25_store = self._load_or_build_indexes(embedder)

        # 4. Retriever
        retriever = Retriever(
            vector_store=vector_store,
            bm25_store=bm25_store,
            embedder=embedder,
            mode=self.retrieval_mode,
            alpha=HYBRID_ALPHA,
        )

        # 5. Pipelines
        self._qa       = QAPipeline(
            retriever=retriever,
            adapter=self._adapter,
            top_k=self.top_k,
            stream=self.stream
        )
        self._generate = GeneratePipeline(
            retriever=retriever, 
            adapter=self._adapter,
            schema_format_path=SCHEMA_FORMAT_PATH,
            top_k=self.top_k
        )
        self._validate = ValidatePipeline(
            retriever=retriever,
            adapter=self._adapter,
            schema_format_path=SCHEMA_FORMAT_PATH,
            top_k=self.top_k
        )

        # 6. Intent classifier
        self._classifier = IntentClassifier(self._adapter)

        self._ready = True
        print("[ETLAssistant] Ready.\n")

    def _load_or_build_indexes(self, embedder: Embedder):
        """
        Return (VectorStore, BM25Store), loading from disk if available
        or building fresh from etl_docs.txt if not.
        """
        faiss_file = f"{FAISS_INDEX_PATH}.faiss"
        bm25_file  = f"{BM25_INDEX_PATH}.bm25"

        if os.path.exists(faiss_file) and os.path.exists(bm25_file):
            print("[ETLAssistant] Loading persisted indexes from disk...")
            vector_store = VectorStore.load(FAISS_INDEX_PATH)
            bm25_store   = BM25Store.load(BM25_INDEX_PATH)
            return vector_store, bm25_store

        print("[ETLAssistant] Building indexes from documentation (first run)...")

        # Chunk the documentation
        chunks = chunk_document(ETL_DOCS_PATH)
        print(f"[ETLAssistant] {len(chunks)} chunks created.")

        # Build BM25 index (fast, no model needed)
        bm25_store = BM25Store()
        bm25_store.build(chunks)

        # Embed all chunks
        texts   = [c["text"] for c in chunks]
        vectors = embedder.embed_batch(texts)

        # Infer dimension from first vector
        dim = vectors.shape[1]
        vector_store = VectorStore(dim=dim)
        vector_store.add(vectors, chunks)

        # Persist to disk
        os.makedirs(INDEX_DIR, exist_ok=True)
        vector_store.save(FAISS_INDEX_PATH)
        bm25_store.save(BM25_INDEX_PATH)

        return vector_store, bm25_store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, user_input: str) -> dict:
        """
        Process a user query end-to-end and return a structured response.

        Parameters
        ----------
        user_input : str
            Raw user input (question, generate request, or JSON to validate).

        Returns
        -------
        dict with keys:
            "intent"  : str           — classified intent
            "answer"  : str | None    — text answer (qa + generate intents)
            "json"    : dict | None   — generated config (generate intent)
            "errors"  : List[str]     — validation errors (validate + generate)
            "valid"   : bool | None   — True/False (validate + generate)
            "stream"  : generator | None — token generator if streaming (qa)
        """
        if not self._ready:
            raise RuntimeError("ETLAssistant.setup() must be called before ask().")

        intent = self._classifier.classify(user_input)
        print(f"[ETLAssistant] Intent: {intent}")

        # -- QA -----------------------------------------------------------
        if intent == INTENT_QA:
            if self.stream:
                token_gen = self._qa.run(user_input, stream=True)
                return {"intent": intent, "answer": None, "json": None,
                        "errors": [], "valid": None, "stream": token_gen}
            else:
                answer = self._qa.run(user_input, stream=False)
                return {"intent": intent, "answer": answer, "json": None,
                        "errors": [], "valid": None, "stream": None}

        # -- GENERATE -----------------------------------------------------
        elif intent == INTENT_GENERATE:
            result = self._generate.run(user_input)
            answer = (
                json.dumps(result["json"], indent=2)
                if result["json"] is not None
                else result["raw"]
            )
            return {
                "intent": intent,
                "answer": answer,
                "json":   result["json"],
                "errors": result["errors"],
                "valid":  result["valid"],
                "stream": None,
            }

        # -- VALIDATE -----------------------------------------------------
        elif intent == INTENT_VALIDATE:
            result = self._validate.run(user_input)
 
            if result["error"]:
                # Pipeline-level failure (e.g. no JSON found in message)
                answer = result["error"]
            elif result["valid"]:
                answer = result["summary"]
            else:
                # Build a readable summary of every issue
                lines = [result["summary"], ""]
                for issue in result["issues"]:
                    severity_icon = "❌" if issue.get("severity") == "error" else "⚠️ "
                    field   = issue.get("field") or "(structural)"
                    message = issue.get("message", "")
                    fix     = issue.get("fix", "")
                    lines.append(f"{severity_icon} [{field}] {message}")
                    if fix:
                        lines.append(f"   → Fix: {fix}")
                answer = "\n".join(lines)
 
            return {
                "intent":  intent,
                "answer":  answer,
                "json":    result["config"],   # the extracted config that was validated
                "errors":  result["issues"],   # list of issue dicts
                "valid":   result["valid"],
                "stream":  None,
            }

        # Fallback (should not reach here)
        return {"intent": intent, "answer": "Could not process your request.",
                "json": None, "errors": [], "valid": None, "stream": None}
        