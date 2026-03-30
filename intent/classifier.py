"""
Classifies a user's input into one of three intents:

    "qa"       — user wants to ask a question answered from the ETL docs
    "generate" — user wants to generate a Lookup operator config JSON
    "validate" — user wants to validate a JSON config they already have

Classification is done by calling the LLM with a tightly constrained
prompt that instructs it to reply with a single word. This avoids
fragile regex parsing of free-form text and leverages the same model
already running locally via Ollama.

Fallback
--------
If the LLM returns an unrecognised label (or the call fails), the
classifier falls back to "qa" so the user always gets a useful response.

Usage
-----
    from intent.classifier import IntentClassifier
    from providers.ollama_adapter import OllamaAdapter

    adapter    = OllamaAdapter()
    classifier = IntentClassifier(adapter)
    intent     = classifier.classify("Can I use TTL in batch mode?")
    # → "qa"
"""

from config.constants import INTENT_GENERATE, INTENT_QA, INTENT_VALIDATE
from llm.providers.ollama_adapter import OllamaAdapter

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an intent classifier for an ETL configuration assistant.

Your job is to read a user message and output EXACTLY ONE of these labels:
    qa        → the user is asking a question about ETL documentation
    generate  → the user wants to generate a Lookup operator configuration JSON
    validate  → the user wants to validate a configuration JSON they provide

Rules:
- Reply with only the label word. No punctuation, no explanation.
- If the user pastes or references a JSON block, lean toward "validate".
- If the user says "create", "generate", "build", "suggest a config", lean toward "generate".
- Otherwise default to "qa".\
"""

_VALID_INTENTS = {INTENT_QA, INTENT_GENERATE, INTENT_VALIDATE}


class IntentClassifier:
    """
    Classifies user input into qa / generate / validate using the LLM.

    Parameters
    ----------
    adapter : OllamaAdapter
        The same adapter used for generation — no extra process needed.
    """

    def __init__(self, adapter: OllamaAdapter):
        self.adapter = adapter

    def classify(self, user_input: str) -> str:
        """
        Classify a user message and return one of the intent label strings.

        Parameters
        ----------
        user_input : str
            The raw message typed by the user.

        Returns
        -------
        str
            One of: "qa", "generate", "validate".
            Falls back to "qa" if the LLM returns an unexpected response.
        """
        try:
            raw: str = self.adapter.complete(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_input,
                stream=False,
            )
            label = raw.strip().lower().rstrip(".")
            if label in _VALID_INTENTS:
                return label

            # Try to match a partial response (e.g. "qa\n" or "validate.")
            for intent in _VALID_INTENTS:
                if intent in label:
                    return intent

        except Exception as exc:
            print(f"[IntentClassifier] Warning: classification failed ({exc}). Defaulting to 'qa'.")

        return INTENT_QA  # safe fallback
    