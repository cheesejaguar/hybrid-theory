#!/usr/bin/env python3
"""Convert results/paper.md to results/paper.pdf with IEEE-style formatting.

Pipeline: paper.md → HTML (markdown lib) → CSS-styled → PDF (weasyprint)

Usage:
    python3 scripts/generate_pdf.py [--input results/paper.md] [--output results/paper.pdf]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import markdown
from weasyprint import HTML

IEEE_CSS = """
@page {
    size: letter;
    margin: 0.75in 0.75in;
    @bottom-center {
        content: counter(page);
        font-family: "Liberation Serif", "Times New Roman", serif;
        font-size: 9pt;
    }
}

body {
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 10pt;
    line-height: 1.35;
    text-align: justify;
    hyphens: auto;
    -webkit-hyphens: auto;
    color: #000;
    max-width: 7in;
    margin: 0 auto;
}

h1 {
    font-size: 20pt;
    text-align: center;
    margin-top: 0;
    margin-bottom: 4pt;
    line-height: 1.2;
}

/* Author line */
h1 + p {
    text-align: center;
    font-size: 11pt;
    margin-bottom: 12pt;
}

h2 {
    font-size: 11pt;
    font-variant: small-caps;
    margin-top: 14pt;
    margin-bottom: 4pt;
}

h3 {
    font-size: 10pt;
    font-style: italic;
    margin-top: 10pt;
    margin-bottom: 4pt;
}

p {
    margin: 0 0 6pt 0;
    text-indent: 0.2in;
}

h2 + p, h3 + p {
    text-indent: 0;
}

/* Abstract */
.abstract {
    margin: 0 0.4in 14pt 0.4in;
    font-size: 9pt;
}

.abstract strong {
    font-variant: small-caps;
    font-size: 10pt;
}

/* Lists */
ol, ul {
    margin: 4pt 0 6pt 0.3in;
    padding: 0;
}

li {
    margin-bottom: 2pt;
}

/* Images */
img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 10pt auto;
}

/* Tables */
table {
    border-collapse: collapse;
    font-size: 9pt;
    margin: 10pt auto;
    break-inside: avoid;
}

th, td {
    border: 1px solid #555;
    padding: 3pt 6pt;
    text-align: center;
}

th {
    background-color: #f0f0f0;
    font-weight: bold;
}

/* Code */
code {
    font-family: "Liberation Mono", "Courier New", monospace;
    font-size: 8.5pt;
    background-color: #f5f5f5;
    padding: 1pt 3pt;
}

pre {
    font-family: "Liberation Mono", "Courier New", monospace;
    font-size: 8pt;
    background-color: #f5f5f5;
    padding: 6pt;
    overflow-x: auto;
    break-inside: avoid;
}

strong {
    font-weight: bold;
}

hr {
    border: none;
    border-top: 0.5pt solid #999;
    margin: 10pt 0;
}

/* Emphasis for table captions */
em {
    font-style: italic;
    font-size: 9pt;
}
"""


def md_to_pdf(input_path: str, output_path: str) -> None:
    """Convert markdown file to IEEE-styled PDF."""
    md_text = Path(input_path).read_text(encoding="utf-8")

    # Convert markdown to HTML
    extensions = ["tables", "toc", "fenced_code", "smarty"]
    html_body = markdown.markdown(md_text, extensions=extensions)

    # Wrap abstract in a div for CSS targeting
    # The abstract section is between <p><strong>Abstract</strong> and the next <h2>
    html_body = html_body.replace(
        '<p><strong>Abstract',
        '<div class="abstract"><p><strong>Abstract'
    )
    # Close abstract div before first h2
    first_h2 = html_body.find("<h2>")
    if first_h2 > 0:
        abstract_close = html_body.rfind("</p>", 0, first_h2)
        if abstract_close > 0:
            html_body = (
                html_body[:abstract_close + 4]
                + "</div>"
                + html_body[abstract_close + 4:]
            )

    # Build full HTML document
    base_dir = str(Path(input_path).parent)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <style>{IEEE_CSS}</style>
</head>
<body>
{html_body}
</body>
</html>"""

    # Generate PDF
    html = HTML(string=html_doc, base_url=base_dir)
    html.write_pdf(output_path)
    print(f"PDF generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert paper.md to IEEE-style PDF")
    parser.add_argument("--input", default="results/paper.md",
                        help="Input markdown file")
    parser.add_argument("--output", default="results/paper.pdf",
                        help="Output PDF file")
    args = parser.parse_args()
    md_to_pdf(args.input, args.output)


if __name__ == "__main__":
    main()
