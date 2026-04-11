"""
Converts the Markdown report to PDF following Anna University UG Thesis format:
- Font: Times New Roman, Size 14
- Line spacing: 1.5
- A4 page size
- Standard academic margins (1 inch)
"""
import markdown
from playwright.sync_api import sync_playwright
import os

def render_md_to_pdf(md_file, pdf_file):
    print(f"Reading {md_file}...")
    with open(md_file, "r") as f:
        md_text = f.read()

    print("Converting Markdown to HTML...")
    html_body = markdown.markdown(md_text, extensions=['tables', 'fenced_code'])

    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Project Report - Quantum vs Classical Weather Prediction</title>
        <style>
            @page {
                size: A4;
                margin: 1in;
            }
            body {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14pt;
                line-height: 1.5;
                color: #000;
                text-align: justify;
            }
            h1 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 18pt;
                font-weight: bold;
                text-align: center;
                text-transform: uppercase;
                margin-top: 30pt;
                margin-bottom: 20pt;
            }
            h2 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 16pt;
                font-weight: bold;
                text-transform: uppercase;
                margin-top: 24pt;
                margin-bottom: 14pt;
            }
            h3 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14pt;
                font-weight: bold;
                margin-top: 18pt;
                margin-bottom: 10pt;
            }
            h4 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14pt;
                font-weight: bold;
                margin-top: 14pt;
                margin-bottom: 8pt;
            }
            p {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14pt;
                margin-bottom: 10pt;
                text-indent: 0;
            }
            li {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14pt;
                margin-bottom: 4pt;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 12pt;
                margin-bottom: 12pt;
                font-size: 12pt;
            }
            th, td {
                border: 1px solid #000;
                padding: 6pt 8pt;
                text-align: left;
                font-family: 'Times New Roman', Times, serif;
            }
            th {
                background-color: #f0f0f0;
                font-weight: bold;
            }
            pre {
                background-color: #f5f5f5;
                padding: 10pt;
                border: 1px solid #ccc;
                font-size: 10pt;
                line-height: 1.3;
                white-space: pre-wrap;
                word-wrap: break-word;
                font-family: 'Courier New', Courier, monospace;
            }
            code {
                font-family: 'Courier New', Courier, monospace;
                font-size: 11pt;
            }
            strong {
                font-weight: bold;
            }
            em {
                font-style: italic;
            }
            hr {
                border: none;
                page-break-after: always;
            }
        </style>
    </head>
    <body>
    """ + html_body + """
    </body>
    </html>
    """

    temp_html = "temp_report.html"
    with open(temp_html, "w") as f:
        f.write(html_content)

    print("Starting Playwright to generate PDF...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        path = "file://" + os.path.abspath(temp_html)
        page.goto(path)

        page.pdf(
            path=pdf_file,
            format="A4",
            margin={"top": "1in", "right": "1in", "bottom": "1in", "left": "1.25in"},
            print_background=True,
            display_header_footer=True,
            header_template="<div></div>",
            footer_template="<div style='font-family: Times New Roman, serif; font-size: 12pt; width: 100%; text-align: center;'><span class='pageNumber'></span></div>"
        )
        browser.close()

    if os.path.exists(temp_html):
        os.remove(temp_html)

    print(f"Successfully generated PDF at: {os.path.abspath(pdf_file)}")

if __name__ == "__main__":
    if not os.path.exists("project_report_long.md"):
        print("Error: project_report_long.md not found! Run generate_long_report.py first.")
    else:
        render_md_to_pdf("project_report_long.md", "Project_Report.pdf")
