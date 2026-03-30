"""
Command-line interface for the ETL Configuration Assistant.

Run
---
    python main.py

The assistant will:
- Build indexes on the first run (takes a minute for embeddings).
- Load persisted indexes on subsequent runs (fast).
- Prompt for input in a loop until the user types "exit" or "quit".

Keyboard shortcuts
------------------
    exit / quit / Ctrl-C / Ctrl-D  → exit the assistant
"""

import sys

from etl_assistant import ETLAssistant

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════╗
║        ETL Operator Configuration Assistant          ║
║  Ask questions, generate configs, or validate JSON   ║
╚══════════════════════════════════════════════════════╝
Type 'exit' or 'quit' to leave.
"""

INTENT_LABELS = {
    "qa":       "📖 QA",
    "generate": "⚙️  Generate",
    "validate": "✅ Validate",
}


def print_streaming(token_generator) -> None:
    """Print streaming tokens as they arrive, then add a final newline."""
    for token in token_generator:
        print(token, end="", flush=True)
    print()  # newline after stream ends


def handle_response(response: dict) -> None:
    """Pretty-print a response dict from ETLAssistant.ask()."""
    label = INTENT_LABELS.get(response["intent"], response["intent"])
    print(f"\n[{label}]")
 
    if response.get("stream") is not None:
        # Streaming QA response
        print_streaming(response["stream"])
 
    elif response.get("answer"):
        print(response["answer"])
 
        # ---- VALIDATE intent feedback --------------------------------
        if response["intent"] == "validate":
            if response.get("error"):
                # Pipeline-level failure already printed in answer; nothing extra needed
                pass
            elif response["valid"]:
                print("\n✅ Configuration is valid.")
            else:
                errors  = [i for i in response["errors"] if i.get("severity") == "error"]
                warnings = [i for i in response["errors"] if i.get("severity") == "warning"]
                if errors:
                    print(f"\n❌ {len(errors)} error(s) found.")
                if warnings:
                    print(f"⚠️  {len(warnings)} warning(s) found.")

    print()  # blank line for readability


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    print(BANNER)

    assistant = ETLAssistant(
        stream=True,             # stream QA responses by default
        retrieval_mode="hybrid", # hybrid search (dense + BM25)
        top_k=5,
    )

    try:
        assistant.setup()
    except Exception as exc:
        print(f"\n[Error] Failed to initialise the assistant: {exc}")
        print("Make sure Ollama is running and the data files are in place.")
        sys.exit(1)

    print("Assistant is ready. Ask away!\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            response = assistant.ask(user_input)
            handle_response(response)
        except Exception as exc:
            print(f"\n[Error] {exc}\n")

def get_response(user_input: str) -> dict:
    """
    Get a response from the assistant for a given user input.

    This is a helper function that can be used for testing or integration
    without running the full command-line interface.

    Parameters
    ----------
    user_input : str
        The user's input string.

    Returns
    -------
    dict
        A structured response containing intent, answer, JSON output,
        validation errors, and streaming generator if applicable.
    """
    assistant = ETLAssistant(
        stream=True,             # stream QA responses by default
        retrieval_mode="hybrid", # hybrid search (dense + BM25)
        top_k=5,
    )
    assistant.setup()
    response = assistant.ask(user_input)
    handle_response(response)
    
    return response


if __name__ == "__main__":
    main()
    
    TEST = False
    if TEST:
        query = """Is this config valid?
{
  "operatorType": "Lookup",
  "executionMode": "Batch",
  "lookupSource": {
    "type": "RDBMS",
    "connectionId": "mysql_connection",
    "tableName": "customers"
  },
  "joinConditions": [
    {
      "sourceField": "customerId",
      "lookupField": "id",
      "operator": "="
    }
  ],
  "cacheSettings": {
    "enabled": true,
    "size": 10000,
    "ttl": 3600,
    "refreshPolicy": "Periodic"
  },
  "outputMapping": {
    "mode": "SelectedFields",
    "fields": [
      "name",
      "email"
    ]
  },
  "errorHandling": {
    "onNoMatch": "UseDefaults",
    "defaultValues": {
      "name": "Unknown Customer",
      "email": ""
    }
  }
}
"""
    
        response = get_response(query)