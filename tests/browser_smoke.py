"""Run after building frontend/. Uses a temporary local server and a fresh browser profile."""

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PORT = 8136
BASE = f"http://127.0.0.1:{PORT}"


def run(browser):
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(8000)
    page.goto(BASE)
    page.get_by_role("button", name="Working hours").click()
    expect(page.locator(".reply h3").first).to_contain_text("Section 25")
    page.get_by_role("button", name="New chat").click()
    question = page.get_by_label("Ask a mining law question")
    question.fill("Section 40 of the Mines Act")
    question.press("Enter")
    expect(page.locator(".citation a").last).to_have_attribute(
        "href", "/api/laws/mines-act/pdf#page=17"
    )
    page.locator(".citation a").first.click()
    expect(page.locator(".provision-text")).to_contain_text("apprentices")
    page.reload()
    expect(page.locator(".provision-text")).to_contain_text("apprentices")
    page.get_by_text("Ask about Section 40", exact=True).click()
    expect(page.get_by_label("Search in")).to_have_value("mines-act")
    expect(page.locator(".reply h3")).to_contain_text("Section 40")
    print("Question → PDF reference → reader deep link → scoped chat passed")

    page.get_by_label("Chat history").click()
    page.locator(".thread").last.locator("button").first.click()
    expect(page.locator(".reply h3").first).to_contain_text("Section 25")
    page.reload()
    expect(page.locator(".reply h3").first).to_contain_text("Section 25")
    page.route("**/api/chat", lambda route: route.abort(), times=1)
    question.fill("Section 23 of the Mines Act")
    question.press("Enter")
    page.get_by_role("button", name="Retry").click()
    expect(page.locator(".question")).to_have_count(2)
    expect(page.locator(".reply h3").last).to_contain_text("Section 23")
    page.get_by_label("Chat history").click()
    page.get_by_text("Clear history").click()
    page.get_by_role("button", name="Delete all").click()
    expect(page.locator(".thread")).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.locator("dialog")).to_have_count(0)
    print("History, reload, failure, retry and confirmed deletion passed")

    page.set_viewport_size({"width": 375, "height": 812})
    nav = page.get_by_role("navigation", name="Main")
    nav.get_by_role("link", name="Law library").click()
    expect(nav.locator('[aria-current="page"]')).to_have_text("Law library")
    page.get_by_label("Edition status").select_option("Repealed")
    expect(page.locator(".law-card")).to_have_count(1)
    page.get_by_label("Edition status").select_option("")
    expect(page.locator(".law-card")).to_have_count(8)
    page.get_by_role("button", name="Acts", exact=True).click()
    expect(page.locator(".law-card")).to_have_count(3)
    page.get_by_role("searchbox").fill("MMDR")
    page.locator(".law-card").click()
    page.get_by_role("searchbox", name="Find by number or keyword").fill("9")
    expect(page.locator(".provision-title")).to_have_count(1)
    page.locator(".provision-title").click()
    expect(page.locator(".provision-text")).to_contain_text("Royalties")
    trail = page.get_by_role("navigation", name="Breadcrumb")
    expect(trail.locator('[aria-current="page"]')).to_have_text("Section 9")
    expect(nav.locator('[aria-current="page"]')).to_have_text("Law library")
    trail.get_by_role("link", name="MMDR Act").click()
    expect(page.locator(".provision-text")).to_have_count(0)
    trail.get_by_role("link", name="Law library").click()
    expect(page.get_by_role("searchbox")).to_have_value("MMDR")
    expect(page.get_by_role("button", name="Acts", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(page.locator(".law-card")).to_have_count(1)
    nav.get_by_role("link", name="AI assistant").click()
    question.fill("draft before reading")
    nav.get_by_role("link", name="About").click()
    nav.get_by_role("link", name="AI assistant").click()
    expect(question).to_have_value("draft before reading")
    page.get_by_role("button", name="New chat").click()
    expect(question).to_have_value("")
    print(
        "Mobile tabs, reader breadcrumbs, saved filters and in-memory chat draft passed"
    )
    page.get_by_label("Use dark mode").click()
    page.reload()
    expect(page.get_by_label("Use light mode")).to_be_visible()
    for url in ["/", "/chat?q=Section%2040", "/laws", "/laws/coal", "/about"]:
        page.goto(BASE + url, wait_until="networkidle")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), url
        if url.startswith("/chat"):
            expect(page.locator(".choose-law button").first).to_be_visible()
    page.goto(BASE + "/chat?q=Section%2040", wait_until="networkidle")
    page.get_by_role(
        "button", name="The Mines Act · Employment", exact=False
    ).first.click()
    expect(page.locator(".reply h3").last).to_contain_text("Section 40")
    expect(page.locator(".Repealed").last).to_be_visible()
    page.get_by_role("button", name="New chat").click()
    question.fill("சுரங்கத்தில் வேலை செய்ய குறைந்தபட்ச வயது என்ன?")
    question.press("Enter")
    expect(page.locator(".plain")).to_contain_text("வயது 18")
    page.get_by_text("Report issue", exact=True).click()
    page.get_by_role("button", name="translation", exact=True).click()
    expect(page.get_by_text("Feedback received.", exact=False)).to_be_visible()
    page.get_by_role("button", name="New chat").click()
    question.fill(
        "compare working hours above ground and below ground under the Mines Act"
    )
    question.press("Enter")
    expect(page.locator(".finding")).to_have_count(2)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="New chat").click()
    for i, (prompt, expected) in enumerate(
        [
            ("mining act 1952 na ena", "suranga thozhilaalargala"),
            ("can you tell about Mining Act 1952", "protected people"),
            ("adhula working hours epdi?", "Section 31"),
            ("Section 40?", "Section 40"),
            ("Tamil la sollu", "வயது 18"),
            ("is it still valid?", "21 November 2025"),
        ],
        1,
    ):
        question.fill(prompt)
        question.press("Enter")
        expect(page.locator(".reply")).to_have_count(i)
        reply = page.locator(".reply").last
        expect(reply).to_contain_text(expected)
        if i <= 2:
            expect(reply.locator(".overview-links a")).to_have_count(3)
            expect(reply.locator(".status-links a").first).to_have_attribute(
                "href", "/laws/osh?section=143"
            )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="New chat").click()
    question.fill("Section 40")
    question.press("Enter")
    expect(page.locator(".choose-law button").first).to_be_visible()
    print(
        "Mobile multilingual overviews, provision follow-ups, status and context reset passed"
    )
    page.get_by_role("button", name="New chat").click()
    for w, h in [
        (320, 568),
        (375, 812),
        (428, 926),
        (768, 1024),
        (800, 600),
        (801, 600),
        (1024, 768),
        (1366, 900),
    ]:
        page.set_viewport_size({"width": w, "height": h})
        for label in ["Home", "Law library", "AI assistant", "About"]:
            nav.get_by_role("link", name=label, exact=True).click()
            expect(nav.locator('[aria-current="page"]')).to_have_text(label)
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), (w, label)
            rect = nav.bounding_box()
            if w <= 800:
                assert abs(rect["y"] + rect["height"] - h) < 2, (w, label, rect)
                if label == "AI assistant":
                    box = page.locator(".input-area").bounding_box()
                    assert box["y"] + box["height"] <= rect["y"] + 1, (box, rect)
            else:
                assert 0 <= rect["y"] < 50, (w, rect)
            assert nav.evaluate(
                "el=>[...el.children].every(a=>a.scrollWidth<=a.clientWidth+1)"
            ), (w, label)
    print(
        "Navigation position, active item, width and composer clearance passed at 8 screen sizes"
    )
    assert not errors, errors
    print("Mobile filters, theme persistence, chat link and route layout passed")


if __name__ == "__main__":
    assert (ROOT / "frontend/build/index.html").exists(), (
        "Run npm run build in frontend first"
    )
    server = subprocess.Popen(
        [
            os.getenv("API_PYTHON", sys.executable),
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
    )
    try:
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urlopen(BASE + "/health", timeout=2) as response:
                    print(response.read().decode())
                break
            except OSError:
                time.sleep(0.4)
        else:
            raise RuntimeError("API did not start")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=os.getenv("CHROMIUM_PATH")
            )
            run(browser)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=15)
