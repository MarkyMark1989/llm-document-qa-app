"""Drive a running Streamlit app in headless Chromium and save a screenshot (used for the report).

    python scripts/screenshot.py --url http://localhost:8501 --out shot.png --question "..." [--file doc.pdf] [--index]
"""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--question", default="")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--index", action="store_true", help="use the Abbreviation index task")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for the answer")
    args = parser.parse_args()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        page.goto(args.url)
        page.get_by_text("Input to AI").first.wait_for(timeout=60000)
        if args.index:
            page.get_by_text("Abbreviation index", exact=True).click()
            page.get_by_role("button", name="Generate abbreviation index").wait_for()
        else:
            box = page.get_by_label("Enter your question:")
            box.fill(args.question)
            box.press("Enter")
        if args.file:
            page.locator("input[type=file]").set_input_files(str(args.file))
            page.get_by_text(args.file.name).first.wait_for(timeout=60000)
        button = "Generate abbreviation index" if args.index else "Submit"
        page.get_by_role("button", name=button).click()
        page.get_by_text("AI Response:").first.wait_for(timeout=args.timeout * 1000)
        page.wait_for_timeout(1500)
        # Streamlit scrolls inside its main panel, so grow the window to fit the content first.
        height = page.evaluate(
            "() => Math.max(...[...document.querySelectorAll('[data-testid=stMain], section.main, .block-container')]"
            ".map(e => e.scrollHeight), document.body.scrollHeight)"
        )
        page.set_viewport_size({"width": 1280, "height": int(height) + 60})
        page.wait_for_timeout(800)
        page.screenshot(path=str(args.out), full_page=True)
        browser.close()
    trim_bottom(args.out)
    print(f"saved {args.out}")


def trim_bottom(path: Path, margin: int = 60) -> None:
    """Cut the empty rows below the last content in the main (white) panel."""
    from PIL import Image

    image = Image.open(path).convert("RGB")
    width, height = image.size
    main = image.crop((int(width * 0.25), 0, width, height)).convert("L")
    last = 0
    for y in range(height - 1, -1, -1):
        row = main.crop((0, y, main.width, y + 1))
        if row.getextrema()[0] < 235:
            last = y
            break
    if last and last + margin < height:
        image.crop((0, 0, width, last + margin)).save(path)


if __name__ == "__main__":
    main()
