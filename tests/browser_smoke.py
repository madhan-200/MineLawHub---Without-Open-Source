"""Run after building frontend/. Uses a temporary local server and a fresh browser profile."""
import os
from pathlib import Path
import subprocess
import sys
import time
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
    expect(page.locator(".reply h3")).to_contain_text("Section 31")
    page.get_by_role("button", name="New chat").click()
    question = page.get_by_label("Ask a mining law question")
    question.fill("Section 40 of the Mines Act")
    question.press("Enter")
    expect(page.locator(".citation a").last).to_have_attribute("href", "/api/laws/mines-act/pdf#page=17")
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
    expect(page.locator(".reply h3")).to_contain_text("Section 31")
    page.reload()
    expect(page.locator(".reply h3")).to_contain_text("Section 31")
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
    page.get_by_label("Toggle menu").click()
    page.get_by_role("link", name="Law library").click()
    expect(page.locator(".law-card")).to_have_count(6)
    page.get_by_role("button", name="Acts", exact=True).click()
    expect(page.locator(".law-card")).to_have_count(2)
    page.get_by_role("searchbox").fill("MMDR")
    page.locator(".law-card").click()
    page.get_by_role("searchbox", name="Find by number or keyword").fill("9")
    expect(page.locator(".provision-title")).to_have_count(1)
    page.locator(".provision-title").click()
    expect(page.locator(".provision-text")).to_contain_text("Royalties")
    page.get_by_label("Use dark mode").click()
    page.reload()
    expect(page.get_by_label("Use light mode")).to_be_visible()
    for url in ["/", "/chat?q=Section%2040", "/laws", "/laws/coal", "/about"]:
        page.goto(BASE + url, wait_until="networkidle")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), url
        if url.startswith("/chat"):
            expect(page.locator(".reply h3")).to_have_count(1)
    assert not errors, errors
    print("Mobile filters, theme persistence, chat link and route layout passed")


if __name__ == "__main__":
    assert (ROOT / "frontend/build/index.html").exists(), "Run npm run build in frontend first"
    server = subprocess.Popen(
        [os.getenv("API_PYTHON", sys.executable), "-m", "uvicorn", "backend.main:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"], cwd=ROOT)
    try:
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urlopen(BASE + "/health", timeout=2) as response:
                    print(response.read().decode())
                break
            except OSError:
                time.sleep(.4)
        else:
            raise RuntimeError("API did not start")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
            run(browser)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=15)
