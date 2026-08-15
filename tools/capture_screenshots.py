"""
Capture dashboard screenshots for the README and docs.

Every image under ``assets/screenshots/`` is produced by this script, so the
documentation can be refreshed after a UI change instead of drifting out of date.

Usage::

    # in one terminal
    make dashboard
    # in another
    python tools/capture_screenshots.py

Requires Playwright::

    pip install playwright

It drives the Chrome already installed on the machine (``channel="chrome"``)
rather than downloading a bundled browser. If you have no Chrome, run
``playwright install chromium`` and pass ``--chromium``.

Screenshots depend on the query-string routing in ``dashboard/app.py``: each page
is reachable by URL, so no clicking is simulated.

Note on sizing: Streamlit scrolls an inner container rather than the document, so
Playwright's ``full_page=True`` captures only the viewport and
``document.body.scrollHeight`` never grows. Each page therefore declares its own
viewport height, tall enough to fit its content in one frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dengue.config import SCREENSHOTS, ensure_dirs  # noqa: E402

# name -> (query string, selector to wait for, viewport height)
SHOTS = {
    "overview": ("page=overview&year=2023", ".js-plotly-plot", 1250),
    "trends": ("page=eda&year=2023", ".js-plotly-plot", 1500),
    # Ends just after the figures: Streamlit virtualises dataframes, so a taller
    # viewport captures the cluster-profile table as an empty grey placeholder.
    "clusters": ("page=clusters&year=2023", "img", 1120),
    "models": ("page=models&year=2023", "img", 1600),
    "predictor": ("page=predictor&year=2023", ".js-plotly-plot", 1150),
}

WIDTH = 1600
SCALE = 2  # retina-quality images for the README


def _scroll_through(page, step: int = 700) -> None:
    """Scroll to the bottom in increments so every lazy image loads, then reset."""
    height = page.evaluate("document.body.scrollHeight")
    offset = 0
    while offset < height:
        offset += step
        page.mouse.wheel(0, step)
        page.wait_for_timeout(250)
        height = page.evaluate("document.body.scrollHeight")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(1_200)


def capture(base_url: str, use_chromium: bool) -> int:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeout
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright is not installed. Run: pip install playwright", file=sys.stderr)
        return 1

    ensure_dirs()
    written = 0

    with sync_playwright() as playwright:
        launch = {"headless": True}
        if not use_chromium:
            launch["channel"] = "chrome"
        browser = playwright.chromium.launch(**launch)

        for name, (query, selector, height) in SHOTS.items():
            url = f"{base_url}/?{query}"
            print(f"  {name:10s} <- {url}  ({WIDTH}x{height})")
            page = browser.new_page(
                viewport={"width": WIDTH, "height": height}, device_scale_factor=SCALE
            )
            page.goto(url, wait_until="networkidle", timeout=60_000)
            # Streamlit streams the page over a websocket after load, so waiting
            # for the document is not enough - wait for real rendered content.
            try:
                page.wait_for_selector(selector, timeout=30_000)
            except PlaywrightTimeout:
                print(f"    warning: {selector!r} never appeared", file=sys.stderr)
            page.wait_for_timeout(2_500)  # let charts finish their transition

            # Streamlit lazy-loads images; without a scroll pass any figure that
            # started below the fold renders blank even inside a tall viewport.
            _scroll_through(page)

            destination = SCREENSHOTS / f"{name}.png"
            page.screenshot(path=str(destination))
            page.close()
            written += 1

        browser.close()

    print(f"\nWrote {written} screenshots to {SCREENSHOTS}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501", help="dashboard base URL")
    parser.add_argument(
        "--chromium",
        action="store_true",
        help="use Playwright's bundled Chromium instead of installed Chrome",
    )
    arguments = parser.parse_args()
    return capture(arguments.url.rstrip("/"), arguments.chromium)


if __name__ == "__main__":
    sys.exit(main())
