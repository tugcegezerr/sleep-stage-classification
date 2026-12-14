"""Render reports/PROJE_RAPORU.md (and the bibliography) to reports/PROJE_RAPORU.pdf.

Small Markdown subset (headings, paragraphs, lists, tables, images, links, bold, code) -> HTML,
then Microsoft Edge headless prints the PDF. No third-party packages are needed.

Usage:  python scripts/report_to_pdf.py
"""
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; color: #000; line-height: 1.45; }
h1 { font-size: 20pt; border-bottom: 3px solid #FF8C42; padding-bottom: 4px; }
h2 { font-size: 15pt; margin-top: 22px; border-bottom: 1px solid #FFC999; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 12.5pt; margin-top: 16px; page-break-after: avoid; }
table { border-collapse: collapse; margin: 8px 0; page-break-inside: avoid; }
th, td { border: 1px solid #DDD; padding: 4px 8px; font-size: 9.5pt; }
th { background: #FFF4E8; }
td.r, th.r { text-align: right; }
img { max-width: 100%; page-break-inside: avoid; }
code { background: #F4F4F4; padding: 0 3px; font-size: 9pt; }
a { color: #0B6E99; text-decoration: none; }
"""


def inline(text, base):
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
            continue
        s = html.escape(part, quote=False)
        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",
                   lambda m: f'<img alt="{m[1]}" src="{(base / m[2]).resolve().as_uri()}">', s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{m[2]}">{m[1]}</a>', s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<i>\1</i>", s)
        out.append(s)
    return "".join(out)


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md, base):
    lines, out, i = md.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", line)
        if m:
            n = len(m[1])
            out.append(f"<h{n}>{inline(m[2], base)}</h{n}>")
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            head, align = cells(line), cells(lines[i + 1])
            right = [a.endswith(":") for a in align]
            rows, i = [], i + 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            th = "".join(f'<th class="{"r" if r else ""}">{inline(c, base)}</th>' for c, r in zip(head, right))
            body = "".join("<tr>" + "".join(f'<td class="{"r" if r else ""}">{inline(c, base)}</td>'
                                            for c, r in zip(row, right)) + "</tr>" for row in rows)
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")
            continue
        if re.match(r"\s*([-*]|\d+\.)\s+", line):
            ordered = bool(re.match(r"\s*\d+\.", line))
            items, i = [], i
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.)\s+", lines[i]):
                item = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and not re.match(r"\s*([-*]|\d+\.)\s+", lines[i]):
                    item += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline(item, base)}</li>")
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue
        para = [line.strip()]
        i += 1
        while (i < len(lines) and lines[i].strip() and not re.match(r"(#{1,4})\s|\s*\||\s*([-*]|\d+\.)\s+", lines[i])):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline(' '.join(para), base)}</p>")
    return "\n".join(out)


def main():
    body = convert((REPORTS / "PROJE_RAPORU.md").read_text(encoding="utf-8"), REPORTS)
    refs = REPORTS / "KAYNAKCA.md"
    if refs.is_file():
        body += '\n<div style="page-break-before:always"></div>\n' + convert(refs.read_text(encoding="utf-8"), REPORTS)
    page = REPORTS / "PROJE_RAPORU.html"
    page.write_text(f'<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Proje Raporu</title>'
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    edge = next((p for p in EDGE if p.is_file()), None)
    if edge is None:
        sys.exit("Microsoft Edge not found; open reports/PROJE_RAPORU.html and print to PDF.")
    pdf = REPORTS / "PROJE_RAPORU.pdf"
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", page.as_uri()], check=True, timeout=120)
    page.unlink()
    print(f"wrote {pdf.relative_to(ROOT)} ({pdf.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
