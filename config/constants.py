"""
Single source of truth for all configuration values across the project.

Changing a value here propagates everywhere — no magic strings scattered
across the codebase.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root of the project (one level above config/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR          = os.path.join(PROJECT_ROOT, "data")
ETL_DOCS_PATH     = os.path.join(DATA_DIR, "etl_docs.txt")
SCHEMA_FORMAT_PATH = os.path.join(DATA_DIR, "schema_format.txt")

# Persisted index files (no extension — each store adds its own)
INDEX_DIR         = os.path.join(PROJECT_ROOT, "index")
FAISS_INDEX_PATH  = os.path.join(INDEX_DIR, "faiss_index")
BM25_INDEX_PATH   = os.path.join(INDEX_DIR, "bm25_index")

# ---------------------------------------------------------------------------
# Ollama / LLM
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL   = "http://localhost:11434"
LLM_MODEL         = "qwen3.5:9b"          # model used for generation
EMBED_MODEL       = "nomic-embed-text"       # model used for embeddings

# Generation parameters forwarded to Ollama
LLM_OPTIONS = {
    "temperature": 0.2,   # low temp for factual / deterministic outputs
    "top_p": 0.9,
    "num_predict": 2048,
}

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

# Default number of chunks to retrieve per query
DEFAULT_TOP_K = 5

# Hybrid search blending weight (1.0 = pure dense, 0.0 = pure sparse)
HYBRID_ALPHA  = 0.6

# Default retrieval mode: "dense" | "sparse" | "hybrid"
DEFAULT_RETRIEVAL_MODE = "hybrid"

# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

# Labels returned by the intent classifier
INTENT_QA       = "qa"         # answer a question from docs
INTENT_GENERATE = "generate"   # generate a schema JSON
INTENT_VALIDATE = "validate"   # validate a user-supplied schema

# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

# Whether the CLI streams tokens by default
DEFAULT_STREAM = True
