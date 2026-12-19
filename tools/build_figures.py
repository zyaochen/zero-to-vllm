#!/usr/bin/env python3
"""Build the article figures from their specs.

Every spec in figures/<article>/NN.json is rendered to book/assets/<article>/fig-NN.svg
by the lark-figure layout engine.

  python3 tools/build_figures.py                 # every spec
  python3 tools/build_figures.py 02 05-gemm      # articles whose folder starts with an argument
  python3 tools/build_figures.py --png 02        # also keep PNG previews in figures/.preview/
  python3 tools/build_figures.py --check         # rebuild into a temp dir, fail if stale
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "figures")
ASSETS = os.path.join(ROOT, "book", "assets")
ENGINE = os.environ.get(
    "LARK_FIGURE", os.path.expanduser("~/.claude/skills/lark-figure/scripts/figure.py")
)

FONTS = (
    "-apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, &quot;PingFang SC&quot;, "
    "&quot;Hiragino Sans GB&quot;, &quot;Microsoft YaHei&quot;, &quot;Noto Sans CJK SC&quot;, "
    "&quot;Source Han Sans SC&quot;, Helvetica, Arial, sans-serif"
)
SVG_OPEN = '<svg xmlns="http://www.w3.org/2000/svg" '


def specs(prefixes):
    out = sorted(glob.glob(os.path.join(FIG, "*", "[0-9][0-9].json")))
    if prefixes:
        out = [
            p
            for p in out
            if any(os.path.basename(os.path.dirname(p)).startswith(x) for x in prefixes)
        ]
    return out


def build(spec, tmp, png):
    """Render one spec into tmp; return (svg text, problems)."""
    cmd = [sys.executable, ENGINE, "build", spec, "-o", tmp]
    if not png:
        cmd.append("--no-render")
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    name = os.path.splitext(os.path.basename(spec))[0]
    try:
        report = json.loads(r.stdout)
    except ValueError:
        return None, [
            (r.stderr or r.stdout).strip().splitlines()[-1:] or ["engine failed"]
        ][0]
    problems = list(report.get("errors", []))
    problems += [
        f"{f.get('code')}: {f.get('msg', f.get('message', ''))}"
        for f in report.get("lint", {}).get("findings", [])
        if f.get("level") == "E"
    ]
    problems += [f"note: {n}" for n in report.get("notes", []) if "ignored" in n]
    if r.returncode != 0 and not problems:
        problems.append(f"engine exit {r.returncode}: {r.stderr.strip()[-300:]}")
    path = os.path.join(tmp, name + ".svg")
    if not os.path.isfile(path):
        return None, problems or ["no SVG written"]
    with open(path, encoding="utf-8") as f:
        svg = f.read()
    if not svg.startswith(SVG_OPEN):
        return None, problems + ["unexpected SVG header"]
    svg = SVG_OPEN + f'font-family="{FONTS}" ' + svg[len(SVG_OPEN) :]
    return svg, problems


def main(argv):
    check = "--check" in argv
    png = "--png" in argv
    prefixes = [a for a in argv if not a.startswith("--")]
    if not os.path.isfile(ENGINE):
        print(
            f"lark-figure engine not found at {ENGINE}; set LARK_FIGURE",
            file=sys.stderr,
        )
        return 2
    todo = specs(prefixes)
    if not todo:
        print("no figure specs matched", file=sys.stderr)
        return 1
    bad = 0
    for spec in todo:
        rel = os.path.relpath(spec, ROOT)
        article = os.path.basename(os.path.dirname(spec))
        target = os.path.join(
            ASSETS, article, "fig-" + os.path.basename(spec)[:-5] + ".svg"
        )
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            svg, problems = build(spec, tmp, png and not check)
            if png and not check and svg is not None:
                chapter = os.path.basename(os.path.dirname(spec))
                prev = os.path.join(FIG, ".preview", chapter)
                os.makedirs(prev, exist_ok=True)
                name = os.path.splitext(os.path.basename(spec))[0]
                if os.path.isfile(os.path.join(tmp, name + ".png")):
                    shutil.copy(
                        os.path.join(tmp, name + ".png"),
                        os.path.join(prev, name + ".png"),
                    )
        if svg is None or any(not p.startswith("note:") for p in problems):
            bad += 1
            print(f"FAIL  {rel}")
            for p in problems:
                print(f"      {p}")
            continue
        for p in problems:
            print(f"WARN  {rel}: {p}")
        if check:
            old = None
            if os.path.isfile(target):
                with open(target, encoding="utf-8") as f:
                    old = f.read()
            if old != svg:
                bad += 1
                print(
                    f"STALE {os.path.relpath(target, ROOT)}: rebuild with tools/build_figures.py"
                )
                continue
            print(f"OK    {rel}")
        else:
            with open(target, "w", encoding="utf-8") as f:
                f.write(svg)
            print(f"BUILT {os.path.relpath(target, ROOT)}")
    print(f"{len(todo) - bad}/{len(todo)} figures ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
