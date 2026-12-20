"""Build the PDF from the checked-in paper and figures, with local fonts and KaTeX."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE / "scripts" / "paper"
KATEX = PAPER / "node_modules" / "katex" / "dist"
FONTS = BASE / "src" / "blindspot" / "ui" / "assets"
SYMBOL = """<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
<circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="2" fill="none"/>
<path d="M12 1v11h11A11 11 0 0 0 12 1" fill="currentColor"/>
<circle cx="10" cy="14" r="3.5" fill="currentColor"/></svg>"""


def document(source: Path) -> str:
    md = MarkdownIt("commonmark", {"html": False}).enable("table")

    def math(m: re.Match[str]) -> str:
        display = m.group().startswith("$$")
        value = m.group()[2:-2] if display else m.group()[1:-1]
        data.append((display, value.strip()))
        return f"MATHPLACE{len(data) - 1}END"

    def replace(m: re.Match[str]) -> str:
        display, value = data[int(m.group(1))]
        return f'<span class="math" data-display="{int(display)}">{html.escape(value)}</span>'

    def figure(m: re.Match[str]) -> str:
        src = (source.parent / m.group(1)).resolve()
        if not src.is_relative_to(BASE / "results" / "figures") or not src.is_file():
            raise ValueError(f"unexpected figure {src}")
        return 'src="' + src.as_uri() + '"'

    data: list[tuple[bool, str]] = []
    pieces = re.split(r"<!-- sheet ([^>]+) -->", source.read_text())
    if pieces[0].strip() or len(pieces) < 3:
        raise ValueError("missing page boundary")
    sections = []
    for number, (topic, body) in enumerate(zip(pieces[1::2], pieces[2::2], strict=True), 1):
        body = re.sub(r"\$\$[^$]+\$\$|\$[^$\n]+\$", math, body)
        body = re.sub(r"MATHPLACE(\d+)END", replace, md.render(body))
        body = re.sub(r'src="([^"]+)"', figure, body)
        sections.append(f"""<section class="sheet" data-topic="{html.escape(topic)}">
<header><strong>{SYMBOL} BLINDSPOT</strong><span>{html.escape(topic)}</span></header>
<main>{body}</main>
<footer><span>Classification diagnostics · v0.1.0</span><span>{number:02d} / {len(pieces) // 2:02d}</span></footer></section>""")
    style = (
        (PAPER / "style.css")
        .read_text()
        .replace("PUBLIC_FONT", next(FONTS.glob("public-sans*.woff2")).as_uri())
        .replace("MONO_FONT", next(FONTS.glob("ibm-plex*.woff2")).as_uri())
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Blindspot | Can confirmed error slices guide labeling?</title>
    <link rel="stylesheet" href="{(KATEX / "katex.min.css").as_uri()}"><style>{style}</style>
    </head><body>{"".join(sections)}</body></html>"""


def build(source: Path, output: Path, proof: bool) -> None:
    if not (KATEX / "katex.min.js").is_file():
        raise ValueError("install the paper dependencies with npm ci --prefix scripts/paper")
    work = BASE / ".local" / "paper"
    work.mkdir(parents=True, exist_ok=True)
    markup = work / "proof.html"
    markup.write_text(document(source))
    staged = work / "proof.pdf"
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 900, "height": 1130})
        page.route("http://**/*", lambda r: r.abort())
        page.route("https://**/*", lambda r: r.abort())
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("requestfailed", lambda r: errors.append(r.url))
        page.goto(markup.as_uri())
        page.emulate_media(media="print")
        page.add_script_tag(path=str(KATEX / "katex.min.js"))
        page.evaluate("""async () => {
          for (const node of document.querySelectorAll(".math")) {
              katex.render(node.textContent,node,{displayMode:node.dataset.display==="1",throwOnError:true,strict:"error",trust:false});
          }
          await document.fonts.ready;
          await Promise.all([...document.images].map(img=>img.decode()));
          if(!document.fonts.check("14px Public") || !document.fonts.check("12px Plex")) throw new Error("missing fonts");
        }""")
        dims = page.evaluate("""() => [...document.querySelectorAll(".sheet")].map(s=>{
           const m=s.querySelector("main"), f=s.querySelector("footer");
           const view=x=>x.getBoundingClientRect();
           const right=Math.max(...[...m.querySelectorAll("table,pre,img,.katex-html")].map(x=>view(x).right-view(m).right),0);
           const slack=view(s).bottom-parseFloat(getComputedStyle(s).paddingBottom)-view(f).height-view(m).bottom;
           return {topic:s.dataset.topic,slack:Math.round(slack),right:Math.round(right),images:m.querySelectorAll("img").length,equations:m.querySelectorAll(".math").length}
        })""")
        page.pdf(
            path=staged, print_background=True, prefer_css_page_size=True, tagged=True, outline=True
        )
        browser.close()
    (work / "layout.json").write_text(json.dumps(dims, indent=2) + "\n")
    print([(i + 1, d["topic"], d["slack"], d["right"]) for i, d in enumerate(dims)])
    from pymupdf import open as pdf_open

    with pdf_open(staged) as pdf:
        print(
            len(pdf),
            "pages,",
            sum(d["images"] for d in dims),
            "figures,",
            sum(d["equations"] for d in dims),
            "math expressions",
        )
        if len(pdf) != len(dims):
            errors.append("wrong page count")
        for i, page in enumerate(pdf):
            if proof:
                page.get_pixmap(matrix=None, dpi=88, alpha=False).save(work / f"page-{i + 1}.png")
            text = page.get_text()
            if f"{i + 1:02d} / {len(dims):02d}" not in text or any(
                x in text for x in ["MATHPLACE", "file://", chr(0xFFFD)]
            ):
                errors.append(f"missing footer or text rendering problem on page {i + 1}")
            if len(page.get_images()) != dims[i]["images"]:
                errors.append(f"missing figure on page {i + 1}")
            if any(link.get("uri", "").startswith("file:") for link in page.get_links()):
                errors.append(f"local link on page {i + 1}")
    for d in dims:
        if d["slack"] < 4 or d["right"] > 1:
            errors.append(f"overflow {d['topic']}")
    if errors:
        raise ValueError(str(errors))
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_bytes(staged.read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--proof", action="store_true")
    cli.add_argument("--output", type=Path, default=BASE / "research" / "report.pdf")
    args = cli.parse_args()
    build(BASE / "research" / "report.md", args.output, args.proof)
