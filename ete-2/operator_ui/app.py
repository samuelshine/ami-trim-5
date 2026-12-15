"""Operator assistant UI for the cold-storage twin.

Run from ete-2/:  python operator_ui/app.py   then open http://127.0.0.1:5078
The notebook must have been run once, so outputs/twin_routes.json exists.
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import twin_assistant as ta  # noqa: E402  (same file the notebook writes)

app = Flask(__name__)
PRESETS = [
    {"label": "Query 1", "now": "09:58", "last_update": "09:00",
     "question": "Which way should the robot go to reach the dispatch door?"},
    {"label": "Query 2", "now": "10:02", "last_update": "10:00",
     "question": "Which way should the robot go to reach the dispatch door?"},
    {"label": "Query 3", "now": "10:05", "last_update": "10:00",
     "question": "Was crate C-18 delivered?"},
    {"label": "Query 4", "now": "10:09", "last_update": "10:00",
     "question": "Is it safe to send the robot now?"},
]


def _args():
    b = request.get_json(force=True)
    for k in ("now", "last_update"):
        ta.minutes(b[k])                       # raises on a bad time, caught below
    return b


def _public(s):
    return {**s, "door": list(s["door"]), "route_cells": [list(c) for c in s["route_cells"]]}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/setup")
def setup():
    try:
        models = [m.model for m in ta.client.list().models if "embed" not in m.model]
        err = None
    except Exception as e:                     # Ollama not running: page still loads
        models, err = [], f"Ollama is not reachable ({e}). Start it with `ollama serve`."
    return jsonify({"presets": PRESETS, "models": models, "default_model": ta.MODEL,
                    "error": err, "rules": {"code": ta.RULES_CODE, "llm_only": ta.RULES_LLM_ONLY}})


@app.post("/api/state")
def state():
    try:
        b = _args()
        s = ta.twin_state(b["now"], b["last_update"])
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    enforce = b.get("enforce", True)
    return jsonify({"state": _public(s), "state_text": ta.state_text(s, enforce),
                    "system": ta.RULES_CODE if enforce else ta.RULES_LLM_ONLY})


@app.post("/api/ask")
def ask():
    try:
        b = _args()
        if not b.get("question", "").strip():
            return jsonify({"error": "Type a question first."}), 400
        r = ta.ask(b["question"].strip(), b["now"], b["last_update"],
                   enforce_staleness=b.get("enforce", True), model=b.get("model") or ta.MODEL)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"answer": r["answer"], "seconds": r["seconds"], "model": r["model"],
                    "messages": r["messages"], "state": _public(r["state"])})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5078, debug=False)
