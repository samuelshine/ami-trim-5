"""Drive the operator UI in Chrome and save one screenshot per brief query.

Needs the app running (python operator_ui/app.py from ete-2/) and Ollama up.
"""
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5078/"
OUT = Path(__file__).with_name("screenshots")
OUT.mkdir(exist_ok=True)
hosts = set()


def ask_preset(page, i, name, enforce=True):
    page.locator("#presets button").nth(i).click()
    if page.is_checked("#enforce") != enforce:
        page.click("#enforce")
    time.sleep(0.4)
    page.click("#ask")
    page.wait_for_function("!document.getElementById('ask').disabled", timeout=300_000)
    time.sleep(0.5)
    page.screenshot(path=str(OUT / name), full_page=True)
    print("saved", name, "|", page.inner_text("#answer")[:120].replace("\n", " "))


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1360, "height": 900}, device_scale_factor=1)
    page.on("request", lambda r: hosts.add(urlparse(r.url).netloc))
    page.goto(URL)
    page.locator("#presets button").first.wait_for()
    for i in range(4):
        ask_preset(page, i, f"0{i + 1}_query{i + 1}.png")
    ask_preset(page, 3, "05_query4_gate_off.png", enforce=False)
    browser.close()

print("Hosts the browser contacted:", sorted(hosts))
assert hosts == {"127.0.0.1:5078"}, hosts
