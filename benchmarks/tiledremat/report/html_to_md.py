# Converts ap_sft_arms_report.html into ap_sft_arms_report.md plus charts/*.png (one PNG per inline SVG chart), so the
# report reads in Markdown viewers (Drive preview, GitHub) that do not render inline SVG. Tables become Markdown tables
# with their caption as a lead-in line; figure captions follow their chart.
#   python3 html_to_md.py   (after build_report.py)
import html
import os
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "ap_sft_arms_report.html")
OUT = os.path.join(HERE, "ap_sft_arms_report.md")
CHARTS = os.path.join(HERE, "charts")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def text(fragment):
    """Inner text of an HTML fragment, whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def cell(fragment):
    return text(fragment).replace("|", "\\|")


def table_md(tbl):
    cap = re.search(r"<caption>(.*?)</caption>", tbl, re.S)
    rows = re.findall(r"<tr>(.*?)</tr>", tbl, re.S)
    grid = []
    for r in rows:
        cells = re.findall(r"<t[hd][^>]*?(?:colspan='(\d+)')?[^>]*>(.*?)</t[hd]>", r, re.S)
        line = []
        for span, c in cells:
            line.append(cell(c))
            line.extend([""] * (int(span) - 1 if span else 0))
        grid.append(line)
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    out = []
    if cap:
        out.append(f"*{text(cap.group(1))}*\n")
    out.append("| " + " | ".join(grid[0]) + " |")
    out.append("|" + "---|" * width)
    out.extend("| " + " | ".join(r) + " |" for r in grid[1:])
    return "\n".join(out)


def svg_png(svg, path):
    w = int(float(re.search(r'width="([\d.]+)"', svg).group(1)))
    h = int(float(re.search(r'height="([\d.]+)"', svg).group(1)))
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(f'<!doctype html><html><body style="margin:0">{svg}</body></html>')
        page = f.name
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={w},{h}", f"--screenshot={path}", f"file://{page}"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.unlink(page)


def main():
    src = open(SRC).read()
    body = src.split("<body>", 1)[1].split("</body>", 1)[0]
    os.makedirs(CHARTS, exist_ok=True)
    blocks = re.findall(r"(<h1>.*?</h1>|<p class=\"note\">.*?</p>|<figure>.*?</figure>|<table>.*?</table>)", body, re.S)
    md, n = [], 0
    for b in blocks:
        if b.startswith("<h1>"):
            md.append("# " + text(b))
        elif b.startswith("<p"):
            md.append(text(b))
        elif b.startswith("<table>"):
            md.append(table_md(b))
        else:
            svg = re.search(r"<svg.*?</svg>", b, re.S).group(0)
            title = text(re.search(r"<title[^>]*>(.*?)</title>", svg, re.S).group(1))
            n += 1
            name = f"chart{n:02d}.png"
            svg_png(svg, os.path.join(CHARTS, name))
            cap = re.search(r"<figcaption>(.*?)</figcaption>", b, re.S)
            # Hover tooltips do not exist in a PNG, so drop the sentences that point to them.
            caption = re.sub(r"\s*(Hover|hover)[^.]*\.", "", text(cap.group(1))).strip() if cap else ""
            md.append(f"## {title}\n\n![{title}](charts/{name})" + (f"\n\n{caption}" if caption else ""))
    open(OUT, "w").write("\n\n".join(md) + "\n")
    print("WROTE", OUT, "charts:", n)


if __name__ == "__main__":
    main()
