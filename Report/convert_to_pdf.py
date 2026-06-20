import os
import sys
from playwright.sync_api import sync_playwright

# Define your file names
INPUT_HTML = "slide_deck.html"
OUTPUT_PDF = "data_science_salary_slides.pdf"


def export_html_to_slides():
    if not os.path.exists(INPUT_HTML):
        print(f"Error: Could not find '{INPUT_HTML}' in the current directory.")
        sys.exit(1)

    # Resolve absolute local path for the browser
    absolute_path = os.path.abspath(INPUT_HTML)
    local_uri = f"file://{absolute_path}"

    print("Spawning headless Chromium browser...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        print(f"Loading {local_uri} ...")
        # networkidle ensures all SVG vectors and fonts finish rendering
        page.goto(local_uri, wait_until="networkidle")

        # Tell the browser to evaluate the @media print CSS block
        page.emulate_media(media="print")

        print("Rendering A4 vector PDF...")

        # Updated to generate a standard A4 PDF
        page.pdf(
            path=OUTPUT_PDF,
            print_background=True,  
            format="A4",            
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )

        browser.close()

    print(f"\nSUCCESS! Slide deck compiled to: {os.path.abspath(OUTPUT_PDF)}")


if __name__ == "__main__":
    export_html_to_slides()