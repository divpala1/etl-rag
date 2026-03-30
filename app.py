import sys
import json
from flask import Flask, render_template, request, Response, stream_with_context
from main import ETLAssistant

app = Flask(__name__)

# Global assistant instance (initialized once)
_assistant = None

def get_assistant():
    global _assistant
    if _assistant is None:
        _assistant = ETLAssistant(
            stream=True,
            retrieval_mode="hybrid",
            top_k=5,
        )
        _assistant.setup()
    return _assistant


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_input = (data or {}).get("message", "").strip()
    if not user_input:
        return {"error": "Empty message"}, 400

    assistant = get_assistant()

    def generate():
        try:
            response = assistant.ask(user_input)
            intent = response.get("intent", "qa")

            # Send intent immediately
            yield f"data: {json.dumps({'type': 'intent', 'intent': intent})}\n\n"

            if response.get("stream") is not None:
                # Streaming QA tokens
                for token in response["stream"]:
                    yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"

            elif response.get("answer"):
                yield f"data: {json.dumps({'type': 'answer', 'text': response['answer']})}\n\n"

            # Send structured metadata for generate/validate
            if intent == "generate" and response.get("answer"):
                # Try to extract JSON block from the answer
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            elif intent == "validate":
                meta = {
                    "type": "validate_result",
                    "valid": response.get("valid", False),
                    "errors": response.get("errors", []),
                    "error": response.get("error"),
                }
                yield f"data: {json.dumps(meta)}\n\n"

            else:
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'text': str(exc)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, port=6060, threaded=True)
