"""Render diagram sources to viewer-proof SVG.

Two source types (chosen per diagram by what routes its edges best):

- *.mmd (Mermaid): small diagrams. Mermaid emits labels as HTML inside
  <foreignObject>, which many image viewers cannot display, so this script
  rewrites each label as native SVG <text> in place (box sizes and edge
  routing untouched).
- *.dot (Graphviz): the dense project map. `dot -Tsvg` with splines=ortho
  gives axis-aligned, individually traceable lines plus native SVG text
  out of the box -- no conversion needed.

Usage:
  .venv/bin/python docs/visuals/render_diagrams.py            # render all
  .venv/bin/python docs/visuals/render_diagrams.py project-map  # one diagram

Requires: npx + @mermaid-js/mermaid-cli (auto-fetched on first run);
  graphviz `dot` binary for *.dot sources (sudo pacman -S graphviz).
"""

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIAGRAMS = ROOT / "diagrams"
RENDERED = ROOT / "rendered"
MMDC = ["npx", "-y", "@mermaid-js/mermaid-cli@11"]
SPACING = {"nodeSpacing": 60, "rankSpacing": 90}

FOREIGN_RE = re.compile(
    r'<foreignObject\s+width="([\d.]+)"\s+height="([\d.]+)">(.*?)</foreignObject>',
    re.S,
)
BR_RE = re.compile(r"<br\s*/?>", re.I)
TAG_RE = re.compile(r"<[^>]+>")


def label_lines(inner: str) -> list[str]:
    parts = BR_RE.split(inner)
    lines = []
    for p in parts:
        t = html.unescape(re.sub(r"\s+", " ", TAG_RE.sub(" ", p))).strip()
        if t:
            lines.append(t)
    return lines or [" "]


def esc(t: str) -> str:
    return (
        t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )


def convert(svg: str) -> tuple[str, int]:
    """Replace every foreignObject label with native SVG text. Returns (svg, n)."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        w, h, inner = float(m.group(1)), float(m.group(2)), m.group(3)
        # Edge labels render smaller in mermaid; match that so text fits its pill.
        start = max(0, m.start() - 400)
        is_edge = "edgeLabel" in svg[start : m.start()]
        fs = 14 if is_edge else 16
        lh = fs + 5
        lines = label_lines(inner)
        cx = w / 2
        top = h / 2 - (len(lines) - 1) * lh / 2
        tspans = "".join(
            f'<tspan x="{cx:.1f}" y="{top + i * lh + fs * 0.35:.1f}">'
            f"{esc(line)}</tspan>"
            for i, line in enumerate(lines)
        )
        count += 1
        return (
            f'<text text-anchor="middle" font-family="Arial, Helvetica, '
            f'sans-serif" font-size="{fs}" fill="#333">{tspans}</text>'
        )

    return FOREIGN_RE.sub(repl, svg), count


def render_one(name: str) -> None:
    import shutil

    out = RENDERED / f"{name}.svg"
    dot_src = DIAGRAMS / f"{name}.dot"
    if dot_src.exists():
        if shutil.which("dot") is None:
            raise RuntimeError(
                "graphviz 'dot' not found (sudo pacman -S graphviz); "
                f"cannot render {name}.dot"
            )
        subprocess.run(
            ["dot", "-Tsvg", str(dot_src), "-o", str(out)],
            check=True,
            cwd=Path.cwd(),
        )
        # Graphviz emits native SVG text already; nothing to convert.
        print(f"{name}: rendered with graphviz dot")
        return
    src = DIAGRAMS / f"{name}.mmd"
    cfg = Path("/tmp/mermaid-spacing.json")
    import json

    cfg.write_text(json.dumps({"flowchart": SPACING}))
    out = RENDERED / f"{name}.svg"
    subprocess.run(
        MMDC
        + ["--configFile", str(cfg), "-i", str(src), "-o", str(out),
           "--backgroundColor", "white"],
        check=True,
        cwd=Path.cwd(),
    )
    svg = out.read_text()
    svg, n = convert(svg)
    out.write_text(svg)
    leftover = len(re.findall(r"<foreignObject", svg))
    print(f"{name}: converted {n} labels, foreignObject left: {leftover}")
    assert leftover == 0, f"{name}: unconverted labels remain"


def main() -> None:
    RENDERED.mkdir(exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    names = sorted(
        {p.stem for p in DIAGRAMS.glob("*.mmd")}
        | {p.stem for p in DIAGRAMS.glob("*.dot")}
    )
    if only:
        names = [only]
    for name in names:
        render_one(name)


if __name__ == "__main__":
    main()
