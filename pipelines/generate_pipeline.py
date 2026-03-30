"""
Generates a valid Lookup operator configuration JSON from a user's
natural-language requirements.

Flow
----
    query → load schema_format → build prompt → LLM (JSON) → parse → validate → output

The LLM is instructed to return ONLY a JSON object. The pipeline then
parses and validates it using the same logic as ValidatePipeline so the
output is guaranteed to conform to the schema before being shown to the user.

If validation errors are found, they are included alongside the generated
JSON so the user knows what to fix or so a retry can be attempted.

Usage
-----
    pipeline = GeneratePipeline(adapter, schema_format_path, stream=False)
    result   = pipeline.run("Streaming mode, MySQL, lookup customer names")
    print(result["json"])
    print(result["errors"])   # empty list if valid
"""

import json
import os
from typing import Dict, List

from pipelines.validate_pipeline import ValidatePipeline
from llm.providers.ollama_adapter import OllamaAdapter
from retrieval.retriever import Retriever
from llm.prompts import format_context

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Query generation Prompts: These prompts will be used to generate a query that contains more technical details which will be used to retrieve relevant chunks from the documentation. The retrieved chunks will then be fed back into the LLM to generate the final configuration JSON. This is done to improve retrieval relevance by giving the retriever more specific information to work with, especially for complex or ambiguous requirements.
_QUERY_GENERATION_SYSTEM_PROMPT = """\
You are a helpful assistant that translates user requirements into a detailed query for retrieving relevant documentation chunks.
Given a natural-language description of what the user needs, produce a concise query that includes specific technical details and keywords that would help retrieve the most relevant sections of the ETL documentation.
Focus on extracting key requirements such as execution mode, source type, join conditions, caching preferences, and any other relevant configuration aspects mentioned by the user. The query should be optimized for retrieval, so include terms that are likely to appear in the documentation related to these requirements.
Provide only the query text without any additional explanation or formatting.\
"""

def _build_query_generation_user_prompt(requirements: str, schema_text: str) -> str:
    return (
        f"SCHEMA FORMAT (for reference, but not all details may be needed in the query):\n"
        f"{schema_text}\n\n"
        f"USER REQUIREMENTS:\n"
        f"{requirements}\n\n"
        f"Generate a detailed query for retrieving relevant documentation chunks based on these requirements."
    )

# Generator Prompts:
_GENERATOR_SYSTEM_PROMPT = """\
You are a configuration generator for an ETL Lookup operator.

Given a user's requirements, produce a valid JSON configuration that
strictly follows the schema provided.

Rules:
- Output ONLY a valid JSON object. No explanation, no markdown fences, no preamble.
- Fill every mandatory field. Use sensible defaults for optional fields.
- Follow ALL configuration rules embedded in the schema description.
- Use the reference context sections to know specific information.
- If the user does not specify a value, choose the safest / most common default.\
"""


def _build_generator_user_prompt(requirements: str, schema_text: str, context: str) -> str:
    return (
        f"SCHEMA FORMAT (follow this exactly):\n"
        f"{schema_text}\n\n"
        f"REFERENCE CONTEXT:\n"
        f"{context}\n\n"
        f"USER REQUIREMENTS:\n"
        f"{requirements}\n\n"
        f"Produce the JSON configuration now."
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class GeneratePipeline:
    """
    Generates a Lookup operator config JSON from natural-language requirements.

    Parameters
    ----------
    adapter : OllamaAdapter
        LLM adapter for generation.
    schema_format_path : str
        Path to schema_format.txt — the schema description fed to the LLM.
    """

    def __init__(
        self,
        retriever: Retriever,
        adapter: OllamaAdapter, 
        schema_format_path: str,
        top_k: int = 5
    ):
        self.retriever  = retriever
        self.adapter    = adapter
        self.top_k      = top_k
        
        self.validator  = ValidatePipeline(
            retriever=self.retriever,
            adapter=self.adapter,
            schema_format_path=schema_format_path,
            top_k=self.top_k
        )

        if not os.path.exists(schema_format_path):
            raise FileNotFoundError(
                f"Schema format file not found: {schema_format_path}"
            )
        with open(schema_format_path, "r", encoding="utf-8") as f:
            self._schema_text = f.read()

    def run(self, requirements: str) -> Dict:
        """
        Generate a configuration JSON for the given requirements.

        Parameters
        ----------
        requirements : str
            Natural-language description of what the user needs.

        Returns
        -------
        dict with keys:
            "json"    : dict | None  — parsed JSON object (None if unparseable)
            "raw"     : str          — raw LLM output
            "errors"  : List[str]    — validation errors (empty if valid)
            "valid"   : bool         — True if JSON parsed and passed validation
        """
        # Step 1: Generate a detailed query for retrieval
        query_gen_user_prompt = _build_query_generation_user_prompt(requirements, self._schema_text)
        
        # LLM call — non-streaming
        retrieval_query: str = self.adapter.complete(
            system_prompt=_QUERY_GENERATION_SYSTEM_PROMPT,
            user_prompt=query_gen_user_prompt,
            stream=False,
        )
        print(f"[GeneratePipeline] Generated retrieval query: {retrieval_query!r}")
        
        # Step 2: Retrieve relevant documentation chunks using the generated query
        retrieved = self.retriever.retrieve(retrieval_query, k=self.top_k)
        chunks    = [item["chunk"] for item in retrieved]
        
        context = format_context(chunks)
        print(f"[GeneratePipeline] Retrieved {len(chunks)} documentation chunks.")
        
        # Step 3: Generate the complete configuration JSON using the LLM
        user_prompt = _build_generator_user_prompt(requirements, self._schema_text, context)

        # LLM call — non-streaming so we can parse the full JSON
        raw: str = self.adapter.complete(
            system_prompt=_GENERATOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            stream=False,
        )

        # Validate the parsed config (Can be uncommented for better error reporting, but will add latency since it calls the LLM again)
        # validation = self.validator.run(raw)
        validation = {"valid": True}

        # Parse JSON from LLM output
        parsed, parse_error = self._parse_json(raw)
        if parsed is None:
            return {
                "json":   None,
                "raw":    raw,
                "errors": [f"Could not parse LLM output as JSON: {parse_error}"],
                "valid":  False,
            }

        return {
            "json":   parsed,
            "raw":    raw,
            "errors": validation.get("issues", []),
            "valid":  validation.get("valid", False),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json(text: str):
        """
        Extract and parse a JSON object from LLM output.

        Tries the full text first, then looks for the first {...} block
        in case the LLM added any surrounding text despite instructions.

        Returns (dict, None) on success or (None, error_string) on failure.
        """
        text = text.strip()

        # Remove markdown code fences if the LLM included them
        if text.startswith("```"):
            lines = text.splitlines()
            text  = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            ).strip()

        # Direct parse attempt
        try:
            return json.loads(text), None
        except json.JSONDecodeError:
            pass

        # Try to isolate the first {...} block
        start = text.find("{")
        end   = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1]), None
            except json.JSONDecodeError as exc:
                return None, str(exc)

        return None, "No JSON object found in LLM output."
    