"""
All prompt templates and context-formatting logic live here.

Keeping prompts in one place makes it easy to iterate on them without
touching inference or retrieval code.

Exported symbols
----------------
    format_context(chunks)          → formatted context block (str)
    build_system_prompt()           → system instruction string
    build_user_prompt(query, ctx)   → full user turn string
"""

from typing import Dict, List


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a precise and helpful assistant that answers questions strictly based \
on the provided document context.

Guidelines:
- Only use information present in the context sections below.
- If the answer is not found in the context, say so clearly — do not guess.
- Keep answers concise and directly relevant to the question.
- When referencing specific information, mention the section it came from.\
"""


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

def format_context(chunks: List[Dict]) -> str:
    """
    Format a list of retrieved chunk dicts into a readable context block.

    Each chunk is rendered as:

        [1] SECTION HEADER:
        Section body text here...

        [2] ANOTHER SECTION:
        More text...

    The sequence number + section header gives the LLM clear attribution
    anchors ("as stated in section [2]...") without being verbose.

    Parameters
    ----------
    chunks : List[Dict]
        Chunk dicts as returned by Retriever.retrieve() — each must have
        at minimum "header" and "content" keys.

    Returns
    -------
    str
        A single formatted string ready to be embedded in the user prompt.
    """
    if not chunks:
        return "No relevant context was found in the document."

    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header  = chunk.get("header", "UNKNOWN SECTION:")
        content = chunk.get("content", "").strip()
        parts.append(f"[{i}] {header}\n{content}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_system_prompt() -> str:
    """
    Return the system instruction string.

    Kept as a function (rather than a bare constant) so subclasses or
    future callers can override it cleanly.
    """
    return SYSTEM_PROMPT


def build_user_prompt(query: str, context: str) -> str:
    """
    Compose the full user-turn message from a query and a formatted context.

    The context is placed before the question so the model reads the
    evidence first and is less likely to rely on prior knowledge.

    Parameters
    ----------
    query : str
        The user's natural-language question.
    context : str
        Output of format_context() — the formatted retrieved chunks.

    Returns
    -------
    str
        The complete user message to pass to the LLM.
    """
    return (
        f"CONTEXT:\n"
        f"{context}\n\n"
        f"QUESTION:\n"
        f"{query}"
    )
    