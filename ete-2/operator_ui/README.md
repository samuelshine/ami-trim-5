# Twin operator UI

- A browser front end for the operator assistant in Q2 (iii).
- It imports `../twin_assistant.py`, the same file the notebook writes.
- So the prompt, the state and the staleness rule match the notebook exactly.

## Run

- Run the notebook once, so `outputs/twin_routes.json` exists.
- Start Ollama with `ollama serve`.
- From `ete-2/`, run `python operator_ui/app.py`.
- Open `http://127.0.0.1:5078`. Port 5077 belongs to Lab 9.

## What the page shows

- Four buttons load the brief's four queries with their times.
- Chips show data age, fresh or stale, and the dispatch decision.
- Python makes all three decisions; the model never sees a raw clock rule.
- The grid draws the route, or hides it when the twin is stale.
- The prompt panel shows the exact system and user messages sent.
- The checkbox turns the code gate off, to repeat the Q2 (iv) test.

## Screenshots

- `python operator_ui/take_screenshots.py` drives Chrome through all five cases.
- It asserts the browser only contacted `127.0.0.1:5078`.

![Query 1 at 09:58: twin 58 min old, route withheld.](screenshots/01_query1.png)

![Query 2 at 10:02: fresh twin, Right x7 to the new door.](screenshots/02_query2.png)

![Query 3 at 10:05: C-18 attempted with no ID, so not confirmed.](screenshots/03_query3.png)

![Query 4 at 10:09: 9 min old, dispatch blocked by code.](screenshots/04_query4.png)

![Query 4 with the code gate off: the rule is only prompt text.](screenshots/05_query4_gate_off.png)
