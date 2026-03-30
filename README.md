# ETL Operator Configuration Assistant

A RAG-based CLI chatbot that helps ETL developers configure **Lookup operators** by:
- Answering questions from the ETL documentation
- Generating valid Lookup operator configuration JSON from natural-language requirements
- Validating existing configuration JSON against all schema rules

---

## Project Structure

```
etl_assistant/
│
├── retrieval/
│   ├── chunker.py          # Section-based document chunker
│   ├── embedder.py         # Ollama embedding wrapper
│   ├── vector_store.py     # FAISS dense index with save/load
│   ├── bm25_store.py       # BM25 sparse index with save/load
│   └── retriever.py        # Configurable hybrid retriever
│
├── llm/
│   ├── client.py              # High-level RAG client
│   ├── prompts.py             # Prompt templates and context formatting
│   └── providers/
│       └── ollama_adapter.py  # Ollama HTTP adapter (streaming + blocking)
│
├── intent/
│   └── classifier.py       # LLM-based intent classifier (qa/generate/validate)
│
├── pipelines/
│   ├── qa_pipeline.py        # Retrieval-augmented QA
│   ├── generate_pipeline.py  # Schema generation from requirements
│   └── validate_pipeline.py  # Pure-Python schema validator
│
├── config/
│   └── constants.py        # All configuration values in one place
│
├── templates/
│   └── index.html          # HTML template for the web interface
│
├── data/
│   ├── etl_docs.txt        # ETL documentation (source of truth for QA)
│   └── schema_format.txt   # Schema description fed to the LLM for generation
│
├── index/                  # Auto-created on first run — persisted indexes
│
├── main.py                 # CLI entry point
├── app.py                  # Flask web interface
├── etl_assistant.py        # Orchestrator class
├── requirements.txt
└── README.md
```

---

## Prerequisites

### 1. Python 3.10+

### 2. Ollama

Install from [ollama.com/download](https://ollama.com/download), then pull the required models:

```bash
ollama pull qwen3.5:9b        # LLM for generation and classification
ollama pull nomic-embed-text    # Embedding model (default)
```

Optional embedding model alternatives (set in `config/constants.py`):
```bash
ollama pull mxbai-embed-large   # Higher quality, slower
```

### 3. Python dependencies

```bash
pip install -r requirements.txt
```

---

## Setup & Running

```bash
# From the project root:
python main.py
```

**First run** — the assistant will embed all documentation chunks and build the FAISS + BM25 indexes. This takes about 30–60 seconds depending on your hardware. Indexes are saved to `index/` and loaded instantly on every subsequent run.

OR

```bash
# Start the web interface
python app.py
```

---

## Usage Examples

### QA — Ask a question

```
You: What's the difference between Dragonfly and RDBMS lookup?
You: Can I use TTL in batch mode?
You: What's the maximum cache size for Dragonfly?
You: Which databases are supported by RDBMS lookup?
```

### Generate — Create a config from requirements

```
You: Generate a config for streaming mode using MySQL to look up customer names by ID
You: Create a batch mode Dragonfly lookup config for product data
You: Build a config with periodic cache refresh and TTL of 300 seconds
```

### Validate — Ask if a config is valid or find issues

```
You: Is this config valid? Config: {"operatorType": "Lookup", "executionMode": "Batch", "cacheSettings": {"ttl": 120}, ...}
```

---

## Configuration

All tuneable values are in `config/constants.py`:

| Constant | Default | Description |
|---|---|---|
| `LLM_MODEL` | `qwen3:latest` | Ollama model for generation |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `DEFAULT_RETRIEVAL_MODE` | `hybrid` | `dense`, `sparse`, or `hybrid` |
| `HYBRID_ALPHA` | `0.6` | Dense weight in hybrid search |
| `DEFAULT_TOP_K` | `5` | Chunks retrieved per query |
| `DEFAULT_STREAM` | `True` | Stream QA responses token-by-token |

---

## How Intent Classification Works

Every user message is classified into one of three intents before being routed:

| Intent | Triggers | Pipeline |
|---|---|---|
| `qa` | General questions | QA Pipeline (RAG) |
| `generate` | "create", "generate", "build a config" | Generate Pipeline |
| `validate` | JSON blocks, "validate this", "is this valid" | Validate Pipeline |

Classification is done by the LLM itself with a constrained single-word prompt — no regex rules to maintain.

---

## Re-building the Index

To force a fresh index rebuild (e.g. after updating `etl_docs.txt`):

```bash
rm -rf index/
python main.py
```

---

## Architecture Decisions
- **Modular design**: Clear separation between retrieval, LLM interaction, intent classification, and pipelines for maintainability and extensibility. This will ensure that the LLM models and retrieval methods can be swapped out or upgraded independently as needed.
- **Hybrid retrieval**: Combining dense (FAISS) and sparse (BM25) retrieval allows for better relevance and coverage, especially given the technical nature of the documentation. The `HYBRID_ALPHA` parameter provides flexibility to tune the balance between the two methods based on the user feedback. Going purely with dense retrieval (embeddings) would have caused issues with recall since the documentation likely contains a lot of specific terminology and structured information that BM25 can capture well. That's why a hybrid approach was chosen to leverage the strengths of both methods.
- **LLM-based intent classification**: Using the same LLM for intent classification keeps the architecture simple and leverages the model's understanding of natural language without needing to maintain separate rule-based classifiers. This also allows for more nuanced understanding of user inputs, especially when they may not follow strict patterns. This approach also makes the system more deterministic and easier to debug, as the classification logic is transparent and can be easily modified by changing the prompt or training data if needed.
- **Additional Query Generation during Generation and Validation**: The generation and validation pipelines include an extra step where the LLM is prompted to generate a query based on the user's requirements or the provided JSON config. This query is then used to retrieve relevant documentation chunks that can provide context for the LLM when generating a new config or validating an existing one. This design choice was made to ensure that the LLM has access to the most relevant information from the documentation, which can improve the accuracy and relevance of the generated configurations and validation results. This way even if the user's input is vague or lacks specific details, the LLM can still retrieve and utilize relevant documentation to fill in the gaps and produce a more informed response. This also helps to ground the LLM's responses in the actual documentation, reducing the chances of hallucination and improving the overall reliability of the assistant.

---

## Complete Workflow
1. **User Input**: The user types a message in the CLI or web interface, which can be a question, a request to generate a config, or a JSON block for validation.
2. **Intent Classification**: The message is sent to the LLM-based intent classifier, which determines whether the user wants to ask a question, generate a config, or validate a config.
3. **Pipeline Routing**: Based on the classified intent, the message is routed to the appropriate pipeline:
   - **QA Pipeline**: The message is treated as a question. The retriever fetches relevant documentation chunks, and the LLM generates a response based on the retrieved context.
    - **Generate Pipeline**: The LLM first generates a query from the user's requirements, retrieves relevant documentation chunks, and then generates a valid Lookup operator configuration JSON.
    - **Validate Pipeline**: The LLM generates a query from the provided JSON config, retrieves relevant documentation chunks, and validates the config against the schema rules, providing feedback on any issues found.
4. **Response**: The generated response from the LLM is returned to the user in the CLI or web interface.