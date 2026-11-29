"""Record full-HD clips of the Streamlit dashboard with Playwright (uses the installed Microsoft Edge).

    streamlit run app.py --server.port 8502      (in another terminal)
    python scripts/record_dashboard.py           -> videos/dash/<scene>.webm
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "videos" / "dash"
URL = "http://localhost:8502"
W, H = 1920, 1080


def idle(page, t=120):
    """Wait until Streamlit has finished running the script (no 'running' status widget)."""
    page.wait_for_timeout(800)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=t * 1000)
    page.wait_for_timeout(1200)


def wait_ready(page, t=90):
    page.wait_for_selector("text=Patrols", timeout=t * 1000)
    idle(page, t)


def tab(page, name):
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(1500)


def scroll(page, total=1200, steps=12, pause=350):
    for _ in range(steps):
        page.mouse.wheel(0, total / steps)
        page.wait_for_timeout(pause)


def scene_live(page):
    page.locator("input[type=number]").first.fill("190")
    page.keyboard.press("Tab")
    page.wait_for_timeout(1000)
    page.get_by_role("button", name="Start live run").click()
    page.wait_for_timeout(75000)


def scene_index(page):
    tab(page, "Frame index")
    page.wait_for_timeout(4000)
    scroll(page, 900, 10, 400)
    page.wait_for_timeout(5000)


def scene_alerts(page):
    tab(page, "Alerts")
    page.wait_for_timeout(4000)
    scroll(page, 1400, 14, 450)
    page.wait_for_timeout(2000)


def scene_objects(page):
    tab(page, "Objects")
    page.wait_for_timeout(3000)
    scroll(page, 700, 8, 400)
    page.wait_for_timeout(6000)


def scene_agent(page):
    tab(page, "Agent")
    box = page.get_by_placeholder("Ask about the patrol")
    box.click()
    box.type("Which incident last night was the most urgent, and what should the guard do?", delay=35)
    box.press("Enter")
    page.wait_for_selector("[data-testid='stChatMessage'] >> nth=1", timeout=180_000)   # assistant reply rendered
    idle(page, 120)
    page.wait_for_timeout(3000)
    scroll(page, 900, 10, 600)
    page.wait_for_timeout(4000)
    page.mouse.wheel(0, -2000)
    page.get_by_role("button", name="One-sentence video summary").click()
    idle(page, 120)
    page.wait_for_timeout(9000)


def scene_rules(page):
    tab(page, "Rules")
    inp = page.get_by_label("Rule request")
    inp.fill("")
    inp.type("Alert me if an unknown person is at the north perimeter at night", delay=35)
    page.wait_for_timeout(800)
    page.get_by_role("button", name="Generate + backtest").click()
    page.wait_for_timeout(14000)
    scroll(page, 600, 6, 500)
    page.wait_for_timeout(3000)


def scene_video(page):
    page.get_by_role("tab", name="Video frames").click()
    page.wait_for_timeout(4000)
    scroll(page, 1600, 16, 500)
    page.wait_for_timeout(2000)


SCENES = {"live": scene_live, "index": scene_index, "alerts": scene_alerts, "objects": scene_objects,
          "agent": scene_agent, "rules": scene_rules, "video": scene_video}


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        for name in names:
            tmp = OUT / f"_tmp_{name}"
            ctx = browser.new_context(viewport={"width": W, "height": H}, color_scheme="dark",
                                      record_video_dir=str(tmp), record_video_size={"width": W, "height": H})
            page = ctx.new_page()
            t0 = time.time()
            page.goto(URL)
            wait_ready(page)
            SCENES[name](page)
            ctx.close()
            vid = next(tmp.glob("*.webm"))
            shutil.move(str(vid), OUT / f"{name}.webm")
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"recorded {name} ({time.time() - t0:.0f}s)")
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCENES))
