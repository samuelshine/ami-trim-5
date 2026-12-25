"""Viva Examiner core: notebook parsing, prompts and Ollama calls.

Everything here talks to the local Ollama server only (default
http://127.0.0.1:11434). No request leaves the machine.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, asdict

import nbformat
import ollama

OLLAMA_HOST = "http://127.0.0.1:11434"
client = ollama.Client(host=OLLAMA_HOST, timeout=180)   # fail loudly, never hang

SECTION_CAP = 2500      # max characters of notebook text per question
OUTPUT_CAP = 600        # max characters kept from one cell output
MIN_SECTION = 300       # sections shorter than this are skipped
NUM_CTX = 8192          # set explicitly so Ollama does not truncate silently
GRADE_TOKENS = 2048     # includes hidden "thinking" tokens (gemma4 uses ~600); stops JSON whitespace loops


# ---------------------------------------------------------------- parsing
@dataclass
class Section:
    idx: int
    title: str
    first_cell: int     # 1-based, as Jupyter shows them
    last_cell: int
    text: str

    def cite(self) -> str:
        if self.first_cell == self.last_cell:
            return f"cell {self.first_cell}"
        return f"cells {self.first_cell}–{self.last_cell}"


def _cell_text(cell) -> str:
    if cell.cell_type == "markdown":
        return cell.source.strip()
    if cell.cell_type != "code":
        return ""
    parts = ["```python\n" + cell.source.strip() + "\n```"]
    for out in cell.get("outputs", []):
        text = ""
        if out.get("output_type") == "stream":
            text = out.get("text", "")
        elif out.get("output_type") in ("execute_result", "display_data"):
            text = out.get("data", {}).get("text/plain", "")
        text = text if isinstance(text, str) else "".join(text)
        text = text.strip()
        if text and "<Figure" not in text:
            parts.append("Output:\n" + text[:OUTPUT_CAP])
    return "\n".join(parts)


def _title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line and not line.startswith("```"):
            return line[:70]
    return fallback


def parse_notebook(raw: bytes | str) -> tuple[str, list[Section]]:
    """Split a notebook into question-sized sections.

    A section starts at every markdown heading and keeps the cells after it,
    until the next heading or until SECTION_CAP characters.
    """
    nb = nbformat.reads(raw if isinstance(raw, str) else raw.decode("utf-8"), as_version=4)
    groups: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for i, cell in enumerate(nb.cells, start=1):
        text = _cell_text(cell)
        if not text:
            continue
        is_heading = cell.cell_type == "markdown" and text.lstrip().startswith("#")
        if current and (is_heading or size + len(text) > SECTION_CAP):
            groups.append(current)
            current, size = [], 0
        current.append((i, text[:SECTION_CAP]))
        size += len(text)
    if current:
        groups.append(current)

    title = "Untitled notebook"
    for cell in nb.cells:
        if cell.cell_type == "markdown" and cell.source.strip().startswith("#"):
            title = _title_of(cell.source, title)
            break

    sections: list[Section] = []
    for g in groups:
        text = "\n\n".join(t for _, t in g)
        if len(text) < MIN_SECTION:
            continue
        sections.append(Section(len(sections), _title_of(g[0][1], f"Cell {g[0][0]}"),
                                g[0][0], g[-1][0], text[:SECTION_CAP]))
    return title, sections


def question_order(sections: list[Section], seed: int, n: int = 6) -> list[int]:
    """Pick n sections spread across the notebook, in notebook order."""
    rng = random.Random(seed)
    ids = [s.idx for s in sections]
    if len(ids) <= n:
        return ids
    # one pick from each of n equal slices, so the viva covers the whole lab
    picks = []
    for k in range(n):
        lo, hi = k * len(ids) // n, (k + 1) * len(ids) // n
        picks.append(rng.choice(ids[lo:hi]))
    return picks


# ---------------------------------------------------------------- models
def list_chat_models() -> list[dict]:
    """Installed models that can chat (embedding-only models are dropped)."""
    out = []
    for m in client.list().models:
        caps = client.show(m.model).capabilities or []
        if "completion" in caps:
            out.append({"name": m.model,
                        "size_gb": round(m.size / 1e9, 1),
                        "params": m.details.parameter_size})
    return sorted(out, key=lambda m: m["size_gb"])


# ---------------------------------------------------------------- prompts
QUESTION_SYSTEM = """You are a viva examiner for a university machine-learning lab.
You will see one excerpt from the student's own lab notebook.
Ask exactly ONE viva question about it, at most 30 words.
Prefer "why" questions: why a choice was made, or why a printed number came out that way.
Never ask about library versions, imports, file paths or anything a student would look up.
The answer must be findable in the excerpt. Do not ask for code to be written.
Reply with the question only, ending in a question mark, no preamble."""

GRADE_SYSTEM = """You are a strict but fair viva examiner grading one answer.
Work in this order:
1. Write the model answer to THE QUESTION from the excerpt, quoting numbers it printed.
2. Say what the student got right, compared with your model answer.
3. Say what they missed. An answer to a different question misses everything.
4. Only then give the score.
Scale: 0 = blank, wrong or answers a different question; 3 = on-topic but vague;
6 = correct but missing the reason or the number; 8 = correct with the reason;
10 = correct, precise and cites the evidence.
Grade ONLY against the excerpt. Keep every text field to one short sentence."""

# Field order matters: the model writes its reference answer before the score.
GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "model_answer": {"type": "string", "minLength": 10},
        "got_right": {"type": "string", "minLength": 3},
        "missed": {"type": "string", "minLength": 3},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "verdict": {"type": "string", "minLength": 3},
    },
    "required": ["model_answer", "got_right", "missed", "score", "verdict"],
}

ASK_SYSTEM = """You answer questions about a student's lab notebook, offline.
Use only the excerpts given. If they do not contain the answer, say so plainly.
Answer in at most 5 short sentences and mention the cell numbers you used."""


def stream_question(model: str, section: Section, seed: int | None = None):
    """Yield the question text token by token.

    A fixed seed makes the same model ask the same question again (useful for demos).
    """
    msgs = [{"role": "system", "content": QUESTION_SYSTEM},
            {"role": "user", "content": f"Notebook excerpt ({section.cite()}):\n\n{section.text}"}]
    opts = {"temperature": 0.7, "num_ctx": NUM_CTX}
    if seed is not None:
        opts["seed"] = seed
    for chunk in client.chat(model=model, messages=msgs, stream=True, options=opts):
        yield chunk.message.content


def grade(model: str, section: Section, question: str, answer: str) -> dict:
    """Structured grade; retries once if a small model returns bad JSON."""
    msgs = [{"role": "system", "content": GRADE_SYSTEM},
            {"role": "user", "content":
                f"Notebook excerpt ({section.cite()}):\n\n{section.text}\n\n"
                f"Question: {question}\n\nStudent answer: {answer or '(no answer)'}"}]
    last_err = None
    for _ in range(2):
        t0 = time.perf_counter()
        resp = client.chat(model=model, messages=msgs, format=GRADE_SCHEMA,
                           options={"temperature": 0.2, "num_ctx": NUM_CTX,
                                    "num_predict": GRADE_TOKENS})
        try:
            g = json.loads(resp.message.content)
            g["score"] = max(0, min(10, int(g["score"])))
            for k in ("verdict", "got_right", "missed", "model_answer"):
                g[k] = str(g.get(k, "")).strip()
            if not answer.strip():
                g["score"] = 0          # never let a model reward a blank answer
            g["seconds"] = round(time.perf_counter() - t0, 1)
            g["cite"] = section.cite()
            return g
        except (ValueError, KeyError, TypeError) as e:
            last_err = e
    raise RuntimeError(f"{model} did not return a valid grade twice ({last_err}).")


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]{3,}", s.lower())}


def top_sections(sections: list[Section], query: str, k: int = 3) -> list[Section]:
    """Keyword-overlap retrieval: cheap, offline, and easy to explain."""
    q = _words(query)
    scored = sorted(sections, key=lambda s: len(q & _words(s.text)), reverse=True)
    return scored[:k]


def stream_answer(model: str, sections: list[Section], query: str, history: list[dict]):
    found = top_sections(sections, query)
    context = "\n\n---\n\n".join(f"[{s.cite()}]\n{s.text}" for s in found)
    msgs = [{"role": "system", "content": ASK_SYSTEM + "\n\nExcerpts:\n\n" + context}]
    msgs += history[-6:]
    msgs.append({"role": "user", "content": query})
    for chunk in client.chat(model=model, messages=msgs, stream=True,
                             options={"temperature": 0.3, "num_ctx": NUM_CTX}):
        yield chunk.message.content


def section_dict(s: Section) -> dict:
    d = asdict(s)
    d["cite"] = s.cite()
    del d["text"]
    return d


if __name__ == "__main__":
    # self-check: every lab notebook in the repo parses into usable sections
    import glob
    for path in sorted(glob.glob("../lab-*/*.ipynb")):
        title, secs = parse_notebook(open(path, "rb").read())
        assert secs, f"no sections in {path}"
        assert all(MIN_SECTION <= len(s.text) <= SECTION_CAP for s in secs)
        print(f"{len(secs):3d} sections  {path}")
    print("chat models:", [m["name"] for m in list_chat_models()])
