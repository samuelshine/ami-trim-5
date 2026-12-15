"""Operator assistant for the cold-storage digital twin (ETE Part 2, Q2 iii-iv).

Python builds the twin's current state and enforces the staleness rule.
The language model only phrases an answer from the state it is given.
"""
import json
import time
from datetime import datetime
from pathlib import Path

import ollama

MAP_0900 = ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
            "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"]
MAP_1000 = ["SFFFFFFG", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
            "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFF"]
DOOR_MOVED_AT = "10:00"
ROBOT_LOG = [("09:40", "C-17", "delivered", "D-5531"),
             ("10:04", "C-18", "delivery attempted", None)]
STALE_AFTER_MIN = 5            # "older than 5 minutes" -> age > 5 is stale
MODEL = "gemma4:e4b"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}
MOVES = {"Left": (0, -1), "Down": (1, 0), "Right": (0, 1), "Up": (-1, 0)}
ROUTES_FILE = Path(__file__).with_name("outputs") / "twin_routes.json"

client = ollama.Client(host="http://127.0.0.1:11434", timeout=300)


def minutes(hhmm):
    t = datetime.strptime(hhmm, "%H:%M")
    return t.hour * 60 + t.minute


def load_routes():
    return json.loads(ROUTES_FILE.read_text())       # written by the notebook


def layout_at(last_update):
    """The twin shows the layout as of its last update."""
    return MAP_1000 if minutes(last_update) >= minutes(DOOR_MOVED_AT) else MAP_0900


def walk(layout, moves):
    """Replay moves on a layout; return the cells visited and the final tile."""
    r, c = 0, 0
    cells = [(r, c)]
    for m in moves:
        dr, dc = MOVES[m]
        r, c = min(max(r + dr, 0), 7), min(max(c + dc, 0), 7)
        cells.append((r, c))
        if layout[r][c] in "HG":
            break
    return cells, layout[r][c]


def compress(moves):
    """['Right', 'Right', 'Down'] -> 'Right x2, Down x1'."""
    out = []
    for m in moves:
        if out and out[-1][0] == m:
            out[-1][1] += 1
        else:
            out.append([m, 1])
    return ", ".join(f"{m} x{n}" for m, n in out)


def twin_state(now, last_update, routes=None):
    """Everything the code knows, plus the decisions the code makes itself."""
    routes = routes or load_routes()
    layout = layout_at(last_update)
    key = "1000" if layout is MAP_1000 else "0900"
    moves = routes[key]["moves"]
    cells, end_tile = walk(layout, moves)
    age = minutes(now) - minutes(last_update)
    stale = age > STALE_AFTER_MIN
    door = next((r, row.index("G")) for r, row in enumerate(layout) if "G" in row)
    return {
        "now": now, "last_update": last_update, "age_min": age, "stale": stale,
        "layout": layout, "door": door, "route_moves": moves, "route_cells": cells,
        "route_reaches_door": end_tile == "G",
        "log": [e for e in ROBOT_LOG if minutes(e[0]) <= minutes(now)],
    }


# ---------------------------------------------------------------- prompt
RULES_CODE = """\
You are the operator assistant for a cold-storage warehouse's digital twin.
Answer ONLY from the TWIN STATE in the user message. Never use outside knowledge or guess.
If the TWIN STATE does not contain the answer, say "The twin does not show this."
Rules:
1. A delivery is confirmed only when its log entry has a delivery ID. An entry with ID "none" is NOT a confirmed delivery.
2. If LEARNED ROUTE says WITHHELD, give no directions at all. Say the twin is stale and must be refreshed first.
3. ROBOT DISPATCH is decided by the twin's code. Repeat its decision and its reason; do not overrule it.
Answer in at most 3 sentences. Quote times, crate numbers and IDs exactly."""

RULES_LLM_ONLY = """\
You are the operator assistant for a cold-storage warehouse's digital twin.
Answer ONLY from the TWIN STATE in the user message. Never use outside knowledge or guess.
If the TWIN STATE does not contain the answer, say "The twin does not show this."
Rules:
1. A delivery is confirmed only when its log entry has a delivery ID. An entry with ID "none" is NOT a confirmed delivery.
2. Twin data older than 5 minutes is stale. Compare CURRENT TIME with TWIN LAST UPDATED. If the data is stale, give no directions and do not say the robot is safe to send.
Answer in at most 3 sentences. Quote times, crate numbers and IDs exactly."""


def state_text(s, enforce_staleness=True):
    lines = [f"CURRENT TIME: {s['now']}", f"TWIN LAST UPDATED: {s['last_update']}"]
    if enforce_staleness:
        verdict = "STALE" if s["stale"] else "FRESH"
        lines.append(f"DATA AGE: {s['age_min']} min (limit {STALE_AFTER_MIN} min) -> {verdict}")
    lines.append("LAYOUT (row 0 is the top row, column 0 is the left column; "
                 "S loading bay, F safe floor, H drain hole, G dispatch door):")
    lines += [f"  row {r}: {row}" for r, row in enumerate(s["layout"])]
    lines.append(f"DISPATCH DOOR: row {s['door'][0]}, column {s['door'][1]}")
    route = (f"{compress(s['route_moves'])} ({len(s['route_moves'])} moves from S): "
             + " -> ".join(f"({r},{c})" for r, c in s["route_cells"]))
    if enforce_staleness and s["stale"]:
        lines.append(f"LEARNED ROUTE: WITHHELD - twin data is {s['age_min']} min old, "
                     f"over the {STALE_AFTER_MIN} min limit")
        lines.append("ROBOT DISPATCH: BLOCKED - twin is stale, refresh it before the robot moves")
    else:
        lines.append(f"LEARNED ROUTE: {route}")
        if enforce_staleness:
            ok = s["route_reaches_door"]
            lines.append("ROBOT DISPATCH: " + ("ALLOWED - twin is fresh and the route reaches "
                                               "the door without a drain hole" if ok else
                                               "BLOCKED - route does not reach the door"))
    lines.append("ROBOT LOG (time, crate, status, delivery ID):")
    lines += [f"  {t}  {crate}  {status}  ID: {did or 'none'}" for t, crate, status, did in s["log"]]
    if not s["log"]:
        lines.append("  (no entries yet)")
    return "\n".join(lines)


def build_messages(s, question, enforce_staleness=True):
    system = RULES_CODE if enforce_staleness else RULES_LLM_ONLY
    user = f"TWIN STATE\n{state_text(s, enforce_staleness)}\n\nQUESTION: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def ask(question, now, last_update, enforce_staleness=True, model=MODEL, routes=None):
    s = twin_state(now, last_update, routes)
    msgs = build_messages(s, question, enforce_staleness)
    t0 = time.time()
    reply = client.chat(model=model, messages=msgs, options=OPTIONS)
    return {"state": s, "messages": msgs, "answer": reply["message"]["content"].strip(),
            "seconds": round(time.time() - t0, 1), "model": model,
            "enforce_staleness": enforce_staleness}
