"""Viva Examiner: a Flask front end for a local Ollama model.

Run:  python app.py   then open http://127.0.0.1:5077
"""

import json
import uuid

import ollama
from flask import Flask, Response, jsonify, render_template, request

import examiner as ex

app = Flask(__name__)
SESSIONS: dict[str, dict] = {}   # one local user, so memory is enough


def _session():
    sid = (request.get_json(silent=True) or {}).get("session") or request.form.get("session")
    if sid not in SESSIONS:
        return None
    return SESSIONS[sid]


def _stream(gen, on_done=None):
    """Send model tokens to the browser as newline-delimited JSON."""
    def body():
        text = ""
        try:
            for token in gen:
                text += token
                yield json.dumps({"token": token}) + "\n"
            if on_done:
                on_done(text)
            yield json.dumps({"done": True}) + "\n"
        except Exception as e:  # shown in the UI, not swallowed
            yield json.dumps({"error": _explain(e)}) + "\n"
    return Response(body(), mimetype="application/x-ndjson")


def _explain(e: Exception) -> str:
    msg = str(e)
    if isinstance(e, ConnectionError) or "connect" in msg.lower():
        return "Ollama is not running. Start it with `ollama serve`, then try again."
    if isinstance(e, ollama.ResponseError) and "not found" in msg:
        return f"That model is not installed. Run `ollama pull` for it first. ({msg})"
    return msg


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def models():
    try:
        return jsonify(ex.list_chat_models())
    except Exception as e:
        return jsonify({"error": _explain(e)}), 503


@app.post("/api/upload")
def upload():
    f = request.files.get("notebook")
    if not f or not f.filename.endswith(".ipynb"):
        return jsonify({"error": "Choose a Jupyter notebook (.ipynb) file."}), 400
    try:
        title, sections = ex.parse_notebook(f.read())
    except Exception as e:
        return jsonify({"error": f"Could not read that notebook: {e}"}), 400
    if not sections:
        return jsonify({"error": "That notebook has no text long enough to ask about."}), 400
    # a seed fixes which sections are picked and how questions are sampled;
    # without one, every viva is different
    seed = int(request.form.get("seed") or uuid.uuid4().int % 10_000)
    n = int(request.form.get("questions", 6))
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"file": f.filename, "title": title, "sections": sections,
                     "order": ex.question_order(sections, seed, n),
                     "seed": seed, "asked": {}, "chat": []}
    return jsonify({"session": sid, "file": f.filename, "title": title,
                    "sections": len(sections),
                    "plan": [ex.section_dict(sections[i]) for i in SESSIONS[sid]["order"]]})


@app.post("/api/question")
def question():
    s, body = _session(), request.get_json()
    if not s:
        return jsonify({"error": "Upload a notebook first."}), 400
    q_no = int(body["q"])
    sec = s["sections"][s["order"][q_no]]

    def save(text):
        s["asked"][q_no] = {"question": text.strip(), "section": sec.idx}
    return _stream(ex.stream_question(body["model"], sec, s["seed"] + q_no), save)


@app.post("/api/grade")
def grade():
    s, body = _session(), request.get_json()
    if not s:
        return jsonify({"error": "Upload a notebook first."}), 400
    q_no = int(body["q"])
    asked = s["asked"].get(q_no)
    if not asked:
        return jsonify({"error": "Ask the question before grading it."}), 400
    try:
        g = ex.grade(body["model"], s["sections"][asked["section"]],
                     asked["question"], body.get("answer", ""))
    except Exception as e:
        return jsonify({"error": _explain(e)}), 502
    asked.update(answer=body.get("answer", ""), grade=g, model=body["model"])
    return jsonify(g)


@app.post("/api/ask")
def ask():
    s, body = _session(), request.get_json()
    if not s:
        return jsonify({"error": "Upload a notebook first."}), 400
    query = body.get("query", "").strip()
    if not query:
        return jsonify({"error": "Type a question first."}), 400
    history = list(s["chat"])

    def save(text):
        s["chat"] += [{"role": "user", "content": query},
                      {"role": "assistant", "content": text}]
    return _stream(ex.stream_answer(body["model"], s["sections"], query, history), save)


@app.post("/api/summary")
def summary():
    s = _session()
    if not s:
        return jsonify({"error": "Upload a notebook first."}), 400
    rows = []
    for q_no in sorted(s["asked"]):
        a = s["asked"][q_no]
        if "grade" in a:
            sec = s["sections"][a["section"]]
            rows.append({"q": q_no + 1, "title": sec.title, "cite": sec.cite(),
                         "score": a["grade"]["score"], "model": a["model"]})
    avg = round(sum(r["score"] for r in rows) / len(rows), 1) if rows else 0
    weakest = min(rows, key=lambda r: r["score"]) if rows else None
    return jsonify({"rows": rows, "average": avg, "weakest": weakest})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5077, debug=False, threaded=True)
