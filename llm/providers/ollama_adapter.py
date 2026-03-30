"""
Low-level adapter that speaks directly to the Ollama HTTP API.

Ollama exposes two relevant endpoints:
    POST /api/chat       — multi-turn messages format (used here)
    POST /api/generate   — single-prompt format (not used)

We use /api/chat with a two-message list (system + user) for every request.
This is single-turn by design: no history is accumulated between calls.

Streaming
---------
Ollama streams NDJSON: one JSON object per line, each with a "message.content"
fragment. A final object carries "done": true. The adapter yields content
fragments one by one when streaming is enabled.

Usage (direct)
--------------
    adapter = OllamaAdapter(model="qwen3:latest")

    # Non-streaming
    reply = adapter.complete(system_prompt, user_prompt, stream=False)
    print(reply)

    # Streaming
    for token in adapter.complete(system_prompt, user_prompt, stream=True):
        print(token, end="", flush=True)
"""

import json
from typing import Generator, Union

import requests


# Default generation parameters — all overridable at construction time.
from config.constants import LLM_MODEL, LLM_OPTIONS, OLLAMA_BASE_URL


class OllamaAdapter:
    """
    Thin HTTP adapter for Ollama's /api/chat endpoint.

    Parameters
    ----------
    model : str
        Ollama model tag, e.g. "qwen3.5:9b", "llama3:8b".
    ollama_url : str
        Base URL of the running Ollama server.
    options : dict | None
        Generation options forwarded to Ollama (temperature, top_p, etc.).
        Merges with DEFAULT_OPTIONS; keys provided here take precedence.
    timeout : int
        Request timeout in seconds. Should be generous for large models.
    """

    CHAT_ENDPOINT = "/api/chat"

    def __init__(
        self,
        model: str = LLM_MODEL,
        ollama_url: str = OLLAMA_BASE_URL,
        options: dict | None = None,
        timeout: int = 120,
    ):
        self.model = model
        self.url = f"{ollama_url}{self.CHAT_ENDPOINT}"
        self.timeout = timeout
        # Merge caller options over defaults
        self.options = {**LLM_OPTIONS, **(options or {})}
        print(f"[OllamaAdapter] Model: {self.model} | URL: {self.url}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self, system_prompt: str, user_prompt: str, stream: bool
    ) -> dict:
        """Assemble the JSON body for a /api/chat request."""
        return {
            "model": self.model,
            "stream": stream,
            "options": self.options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "think": False
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        stream: bool = False,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Send a completion request to Ollama.

        Parameters
        ----------
        system_prompt : str
            The system instruction (sets model behaviour / persona).
        user_prompt : str
            The user message (context + question).
        stream : bool
            If True, returns a generator that yields string tokens as they
            arrive. If False, blocks until the full response is ready and
            returns it as a single string.

        Returns
        -------
        str
            The full response text (when stream=False).
        Generator[str, None, None]
            Token-by-token generator (when stream=True).

        Raises
        ------
        requests.HTTPError
            If Ollama returns a non-2xx status code.
        requests.ConnectionError
            If Ollama is not running or unreachable.
        """
        payload = self._build_payload(system_prompt, user_prompt, stream)

        if stream:
            return self._stream(payload)
        else:
            return self._complete_blocking(payload)

    # ------------------------------------------------------------------
    # Blocking (non-streaming) path
    # ------------------------------------------------------------------

    def _complete_blocking(self, payload: dict) -> str:
        """POST to Ollama and return the full response text."""
        response = requests.post(
            self.url, json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        data = response.json()
        if data.get('done', False):
            return data.get('message', {}).get('content', '')
        else:
            raise ValueError(f"Unexpected error for output: {data}")

    # ------------------------------------------------------------------
    # Streaming path
    # ------------------------------------------------------------------

    def _stream(self, payload: dict) -> Generator[str, None, None]:
        """
        POST to Ollama with stream=True and yield content tokens.

        Ollama returns NDJSON: each line is a JSON object.
        We yield the "message.content" field from each until "done" is True.
        """
        with requests.post(
            self.url,
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                if not raw_line:
                    continue  # skip keep-alive blank lines
                chunk = json.loads(raw_line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done", False):
                    break
                