"""Drive the real app in Chrome and save the demo screenshots.

Needs the app running (python app.py) and Ollama up. Answers typed into the
viva come from demo_answers.json, written after a dry run with the same seed.
"""

import html
import json
import subprocess
import sys
import time
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5077/?seed=7"
NOTEBOOK = "../lab-7/Grad_CAM_VGG16_AlexNet.ipynb"
BIG, SMALL, STREAM = "gemma4:e4b", "qwen2.5:0.5b", "qwen2.5:14b"
OUT = "screenshots"
DEMO = json.load(open("demo_answers.json"))
hosts = set()


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.rstrip()


def terminal(page, path: str, blocks: list[tuple[str, str]]):
    """Screenshot real command output in a plain terminal-style page."""
    body = "".join(f'<div class="p">$ {html.escape(c)}</div><pre>{html.escape(o)}</pre>' for c, o in blocks)
    page.set_content(f"""<html><body style="margin:0"><div id="t" style="background:#1E222A;color:#D8DEE9;
      font:14px/1.5 Menlo,monospace;padding:22px 26px 6px;width:fit-content;min-width:760px">
      <style>.p{{color:#8FBF7F}} pre{{margin:0 0 16px;font:inherit}}</style>{body}</div></body></html>""")
    page.locator("#t").screenshot(path=f"{OUT}/{path}")


def entry(page, n):
    return page.locator("#entries .entry").nth(n)


def wait_question(page, n):
    page.locator("#entries .entry").nth(n).locator(".answer").wait_for(state="visible", timeout=120_000)


def shot(page, name, el=None):
    if el is not None:                   # put the element's top at the top of the view
        time.sleep(1.2)                  # let the app's own smooth scroll finish first
        el.evaluate("e => { e.scrollIntoView({block: 'start'}); window.scrollBy(0, -24); }")
    time.sleep(0.6)
    page.screenshot(path=f"{OUT}/{name}")
    print("saved", name)


def stream_shot(ctx):
    """4. A model without hidden thinking, caught mid-question."""
    pg = ctx.new_page()
    pg.on("request", lambda r: hosts.add(urlparse(r.url).netloc))
    pg.goto(URL)
    pg.locator("#model option").first.wait_for(state="attached")
    pg.select_option("#model", STREAM)
    pg.set_input_files("#file", NOTEBOOK)
    pg.wait_for_function(
        "() => { const q = document.querySelector('#entries .question');"
        " return q && q.classList.contains('typing') && q.textContent.length > 25; }",
        polling=30, timeout=120_000)
    pg.screenshot(path=f"{OUT}/04_question_streaming.png")
    print("saved 04_question_streaming.png")
    wait_question(pg, 0)
    pg.close()


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    ctx = browser.new_context(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    if "--only-stream" in sys.argv:          # retake one shot without redoing the viva
        stream_shot(ctx); browser.close(); sys.exit()
    stream_shot(ctx)
    page = ctx.new_page()
    page.on("request", lambda r: hosts.add(urlparse(r.url).netloc))

    # 1. models on disk
    term = ctx.new_page()
    terminal(term, "01_ollama_list.png", [("ollama --version", sh("ollama --version")),
                                          ("ollama list", sh("ollama list"))])

    # 2. empty app, model list expanded for the picture
    page.goto(URL)
    page.locator("#model option").first.wait_for(state="attached")
    page.select_option("#model", BIG)
    page.evaluate("""() => { const s = document.querySelector('#model');
                             s.size = s.options.length; s.style.height = 'auto'; }""")
    shot(page, "02_empty_model_list.png")
    page.evaluate("() => { const s = document.querySelector('#model'); s.size = 0; }")

    # 3. upload; gemma4 thinks first, then sends the question in one burst
    page.set_input_files("#file", NOTEBOOK)
    wait_question(page, 0)
    shot(page, "03_notebook_uploaded.png")

    # Flask's open connections while it works: only the local Ollama port
    flask_pid = sh("lsof -tiTCP:5077 -sTCP:LISTEN")
    conns = []

    # 5-6, 9. the viva, answered from demo_answers.json
    for n, ans in enumerate(DEMO["answers"]):
        if n > 0:
            wait_question(page, n)
        entry(page, n).locator(".answer").fill(ans)
        entry(page, n).locator(".submit" if ans else ".skip").click()
        time.sleep(1.5)
        conns.append(sh(f"lsof -nP -iTCP -a -p {flask_pid}"))
        entry(page, n).locator(".score").wait_for(state="visible", timeout=180_000)
        time.sleep(0.9)
        if n == DEMO["good"]:
            shot(page, "05_good_answer_graded.png", entry(page, n))
        if n == DEMO["weak"]:
            shot(page, "06_weak_answer_graded.png", entry(page, n))
    page.locator(".sheet").wait_for(timeout=60_000)
    shot(page, "09_marks_sheet.png", page.locator(".sheet"))

    terminal(term, "01b_ollama_ps.png", [("ollama ps", sh("ollama ps"))])

    # 7. free-text question in Ask mode
    page.click("#tab-ask")
    page.fill("#ask-input", DEMO["ask"])
    page.click("#ask-btn")
    page.locator("#ask .timing").wait_for(timeout=180_000)
    shot(page, "07_ask_the_notebook.png")

    # 8. same first question and answer, tiny model
    small = ctx.new_page()
    small.on("request", lambda r: hosts.add(urlparse(r.url).netloc))
    small.goto(URL)
    small.locator("#model option").first.wait_for(state="attached")
    small.select_option("#model", SMALL)
    small.set_input_files("#file", NOTEBOOK)
    wait_question(small, 0)
    entry(small, 0).locator(".answer").fill(DEMO["answers"][0])
    entry(small, 0).locator(".submit").click()
    entry(small, 0).locator(".score").wait_for(state="visible", timeout=120_000)
    time.sleep(0.9)
    shot(small, "08_small_model_q1.png", entry(small, 0))
    page.click("#tab-viva")
    shot(page, "08_big_model_q1.png", entry(page, 0))

    # 10. network proof
    terminal(term, "10_network_local_only.png", [
        ("# every host the browser contacted during the demo", "\n".join(sorted(hosts))),
        (f"lsof -nP -iTCP -a -p {flask_pid}   # Flask, while grading", conns[0]),
        ("# Ollama's own listening socket", sh("lsof -nP -iTCP:11434 -sTCP:LISTEN")),
    ])
    browser.close()

assert hosts <= {"127.0.0.1:5077"}, f"unexpected hosts: {hosts}"
print("hosts contacted:", hosts)
