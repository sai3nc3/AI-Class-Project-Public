"""Manual browser test (not run by pytest). Needs: pip install playwright && python -m playwright install chromium,
and the app running on http://127.0.0.1:8501. Usage: python tests/ui_browser_check.py <screenshot_dir>"""
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path(sys.argv[1])
URL = "http://127.0.0.1:8501"

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(URL)
    page.get_by_text("Offline demo mode (no cloud, no key)").click()
    page.get_by_text("I understand that cost estimates are calibrated").click()
    page.get_by_role("button", name="Continue →").click()

    page.get_by_text("…or load a synthetic sample").wait_for()
    page.locator('[data-testid="stSelectbox"]').click()
    page.get_by_role("option", name="01_client_email.txt").click()

    marks = page.locator("mark[data-s]")
    marks.first.wait_for(timeout=120_000)
    print("marks rendered:", marks.count())
    tip = page.get_by_text("double-click any highlighted redaction").count()
    print("tip visible:", tip > 0)

    target = page.locator("mark[data-s]", has_text="Dana Whitfield").first
    target.dblclick()
    dlg = page.get_by_role("dialog")
    dlg.wait_for(timeout=30_000)
    print("dialog text:", dlg.inner_text().replace("\n", " | ")[:220])
    page.screenshot(path=str(OUT / "1_confirm_dialog.png"))

    dlg.get_by_role("button", name="Yes, unredact").click()
    page.get_by_text("Unredacted by you").wait_for(timeout=60_000)
    outgoing = page.locator(".ar-panel").nth(1).inner_text()
    print("outgoing contains plain 'Dana Whitfield':", outgoing.count("Dana Whitfield"), "time(s)")
    print("outgoing still has [PERSON_1]:", outgoing.count("[PERSON_1]"), "time(s)")
    page.get_by_text("Unredacted by you").scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / "2_after_unredact.png"))

    approve = page.get_by_role("button", name="✅ Approve & Send")
    print("approve disabled before affirm:", approve.is_disabled())
    page.get_by_text("I affirm that I have reviewed the redactions").click()
    expect(approve).to_be_enabled(timeout=30_000)
    print("approve enabled after affirm:", approve.is_enabled())
    page.get_by_text("I affirm that I have reviewed the redactions").scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / "3_affirmation.png"))
    b.close()
