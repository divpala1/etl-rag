"""
Validates a Lookup operator configuration JSON provided (or referenced) by
the user in a natural-language query.

Flow
----
    query → extract JSON → generate retrieval query (LLM) → retrieve chunks
          → build validation prompt → LLM → parse verdict → output

The pipeline expects the user's message to contain the raw JSON they want
validated, either inline or as the only structured block.  The LLM is
asked to return a structured JSON verdict (not the corrected config), so
the user gets targeted, actionable feedback rather than a full replacement.

Usage
-----
    pipeline = ValidatePipeline(retriever, adapter, schema_format_path)
    result   = pipeline.run('Is this config valid? {"executionMode": "batch", ...}')
    print(result["valid"])          # True / False
    print(result["issues"])         # list of issue dicts  (empty if valid)
    print(result["summary"])        # human-readable summary from the LLM
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from llm.providers.ollama_adapter import OllamaAdapter
from retrieval.retriever import Retriever
from llm.prompts import format_context


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# --- Query generation ---
_QUERY_GENERATION_SYSTEM_PROMPT = """\
You are a helpful assistant that translates user requirements into a detailed
query for retrieving relevant documentation chunks.

Given a natural-language description and a JSON configuration snippet, produce
a concise query that includes specific technical details and keywords that would
help retrieve the most relevant sections of the ETL documentation needed to
validate this configuration.

Focus on extracting key aspects such as execution mode, source type, join
conditions, caching preferences, and any other configuration fields present.
The query should be optimised for retrieval, so include terms that are likely
to appear in the documentation related to these fields.

Provide only the query text — no explanation, no formatting.\
"""


def _build_query_generation_user_prompt(user_query: str, config_json: str, schema_text: str) -> str:
    return (
        f"SCHEMA FORMAT (for reference):\n"
        f"{schema_text}\n\n"
        f"USER QUERY:\n"
        f"{user_query}\n\n"
        f"CONFIG JSON TO VALIDATE:\n"
        f"{config_json}\n\n"
        f"Generate a detailed retrieval query for validating this configuration."
    )


# --- Validator ---
_VALIDATOR_SYSTEM_PROMPT = """\
You are a strict validator for ETL Lookup operator configurations.

Your job is to check whether a given JSON configuration is correct according
to the schema and the reference documentation provided.

Rules:
- Return ONLY a valid JSON object.  No explanation, no markdown fences.
- The JSON object MUST have exactly these top-level keys:
    "valid"   : boolean  — true only if there are NO issues at all
    "issues"  : array    — each element is an object with keys:
                    "field"    : string  — dot-path of the offending field
                                          (e.g. "cacheConfig.maxSize")
                                          Use "" if the issue is structural.
                    "severity" : string  — "error" | "warning"
                    "message"  : string  — what is wrong
                    "fix"      : string  — what the user should change
                                          (describe the fix, do NOT output
                                          a corrected JSON blob)
    "summary" : string   — one or two sentences summarising the overall result

- If the configuration is fully valid, set "valid" to true and "issues" to [].
- List every issue you find; do not stop after the first one.
- Do NOT output the corrected JSON anywhere in your response.\
"""


def _build_validator_user_prompt(
    user_query: str,
    config_json: str,
    schema_text: str,
    context: str,
) -> str:
    return (
        f"SCHEMA FORMAT (validate strictly against this):\n"
        f"{schema_text}\n\n"
        f"REFERENCE CONTEXT (documentation excerpts):\n"
        f"{context}\n\n"
        f"USER QUERY:\n"
        f"{user_query}\n\n"
        f"CONFIG JSON TO VALIDATE:\n"
        f"{config_json}\n\n"
        f"Validate the config now and return the JSON verdict."
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class ValidatePipeline:
    """
    Validates a Lookup operator config JSON given a natural-language query.

    Parameters
    ----------
    retriever : Retriever
        Fully initialised retriever (VectorStore + BM25 + Embedder loaded).
    adapter : OllamaAdapter
        LLM adapter for generation.
    schema_format_path : str
        Path to schema_format.txt — the schema description fed to the LLM.
    top_k : int
        Number of documentation chunks to retrieve per query.
    """

    def __init__(
        self,
        retriever: Retriever,
        adapter: OllamaAdapter,
        schema_format_path: str,
        top_k: int = 5,
    ):
        self.retriever = retriever
        self.adapter   = adapter
        self.top_k     = top_k

        if not os.path.exists(schema_format_path):
            raise FileNotFoundError(
                f"Schema format file not found: {schema_format_path}"
            )
        with open(schema_format_path, "r", encoding="utf-8") as f:
            self._schema_text = f.read()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, user_query: str) -> Dict:
        """
        Validate the JSON configuration embedded in *user_query*.

        Parameters
        ----------
        user_query : str
            Natural-language message from the user that contains (or refers to)
            the JSON config they want validated.

        Returns
        -------
        dict with keys:
            "valid"   : bool         — True if the config passed all checks
            "issues"  : list[dict]   — validation issues (empty if valid)
                        Each issue has: field, severity, message, fix
            "summary" : str          — human-readable summary
            "raw"     : str          — raw LLM output for debugging
            "config"  : dict | None  — the extracted config that was validated
            "error"   : str | None   — pipeline-level error (not a config issue)
        """
        # Step 1: Extract the JSON config from the user's query
        config_dict, config_str, extract_error = self._extract_config(user_query)

        if config_dict is None:
            return {
                "valid":   False,
                "issues":  [],
                "summary": "Could not find a JSON configuration in your message.",
                "raw":     "",
                "config":  None,
                "error":   extract_error,
            }

        # Step 2: Generate a focused retrieval query via the LLM
        query_gen_prompt = _build_query_generation_user_prompt(
            user_query, config_str, self._schema_text
        )
        retrieval_query: str = self.adapter.complete(
            system_prompt=_QUERY_GENERATION_SYSTEM_PROMPT,
            user_prompt=query_gen_prompt,
            stream=False,
        )
        print(f"[ValidatePipeline] Generated retrieval query: {retrieval_query!r}")

        # Step 3: Retrieve relevant documentation chunks
        retrieved = self.retriever.retrieve(retrieval_query, k=self.top_k)
        chunks    = [item["chunk"] for item in retrieved]
        context   = format_context(chunks)
        print(f"[ValidatePipeline] Retrieved {len(chunks)} documentation chunks.")

        # Step 4: Ask the LLM to validate and return a structured verdict
        validator_prompt = _build_validator_user_prompt(
            user_query, config_str, self._schema_text, context
        )
        raw: str = self.adapter.complete(
            system_prompt=_VALIDATOR_SYSTEM_PROMPT,
            user_prompt=validator_prompt,
            stream=False,
        )

        # Step 5: Parse the LLM verdict
        verdict, parse_error = self._parse_json(raw)
        if verdict is None:
            return {
                "valid":   False,
                "issues":  [],
                "summary": "The validator returned an unreadable response.",
                "raw":     raw,
                "config":  config_dict,
                "error":   f"Could not parse LLM verdict as JSON: {parse_error}",
            }

        # Step 6: Normalise and return
        return {
            "valid":   bool(verdict.get("valid", False)),
            "issues":  verdict.get("issues", []),
            "summary": verdict.get("summary", ""),
            "raw":     raw,
            "config":  config_dict,
            "error":   None,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_config(text: str) -> Tuple[Optional[dict], str, Optional[str]]:
        """
        Extract the first JSON object found in *text*.

        Returns
        -------
        (parsed_dict, json_string, error_message)
            parsed_dict  — the parsed config, or None on failure
            json_string  — the raw JSON string that was found (for prompting)
            error_message — description of the failure, or None on success
        """
        # Strip markdown fences first
        cleaned = re.sub(r"```(?:json)?\s*([\s\S]*?)```", r"\1", text).strip()

        # Try the whole cleaned text
        try:
            parsed = json.loads(cleaned)
            return parsed, json.dumps(parsed, indent=2), None
        except json.JSONDecodeError:
            pass

        # Try to isolate the first outermost {...} block
        start = cleaned.find("{")
        end   = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                parsed = json.loads(candidate)
                return parsed, json.dumps(parsed, indent=2), None
            except json.JSONDecodeError as exc:
                return None, "", f"Found a JSON-like block but could not parse it: {exc}"

        return None, "", (
            "No JSON object found in your message. "
            "Please paste the configuration JSON you want to validate."
        )

    @staticmethod
    def _parse_json(text: str) -> Tuple[Optional[dict], Optional[str]]:
        """
        Parse the LLM's verdict JSON, stripping any accidental markdown fences.

        Returns (dict, None) on success or (None, error_string) on failure.
        """
        text = text.strip()

        if text.startswith("```"):
            lines = text.splitlines()
            text  = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            ).strip()

        try:
            return json.loads(text), None
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end   = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1]), None
            except json.JSONDecodeError as exc:
                return None, str(exc)

        return None, "No JSON object found in LLM output."
    