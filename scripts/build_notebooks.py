#!/usr/bin/env python3
"""Build the student and solution notebooks of each lab from one source file.

Source: notebooks/src/<LAB>.py, plain Python with the full solution.
Output: notebooks/m<N>/<LAB>.ipynb (gaps, no outputs) and notebooks/solutions/<LAB>.ipynb.
A source named catch-up-*.py has no gaps and gives one notebook in notebooks/catch-up/.

Source format
  # %% [markdown] <tag> [solution|student]   Markdown cell; every line starts with "# "
  # %% <tag> [solution|student]              code cell
  # %% include <name>                        cell taken from notebooks/src/_common.py
  # %% course-config                         filled from the Quarto profile (sync_config.py)
  code  #? student code                      a gap: the solution keeps the left side,
                                             the student version gets the right side
                                         (mark it `# FILL IN: ...`, name it in the task text)
  # %pip install ...                         a notebook magic, written as a comment
A cell marked `solution` or `student` appears only in that version.

Usage: python scripts/build_notebooks.py [--profile dev|ess] [--check]
  --check  change nothing; exit code 1 if a notebook differs from its source.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_config import TAG, cell_source, read_profile  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "src"
VERSIONS = ("student", "solution")


def parse(path: Path) -> list[dict]:
    """Split a source file into cells; text before the first marker is ignored."""
    cells = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            words = line[4:].split()
            markdown = words[:1] == ["[markdown]"]
            words = words[1:] if markdown else words
            cells.append({"markdown": markdown, "words": words, "lines": []})
        elif cells:
            cells[-1]["lines"].append(line)
    return cells


def code_line(line: str, version: str) -> str:
    if "#?" in line:
        solution, student = line.split("#?", 1)
        indent = line[: len(line) - len(line.lstrip())]
        line = indent + student.strip() if version == "student" else solution.rstrip()
    return re.sub(r"^(\s*)# %(?=\w)", r"\1%", line)


def build(path: Path, version: str, config: list[str]) -> dict:
    common = {c["words"][0]: c for c in parse(SRC / "_common.py")}
    out = []
    for cell in parse(path):
        if cell["words"][:1] == ["include"]:
            cell = common[cell["words"][1]]
        words = cell["words"]
        only = [w for w in words if w in VERSIONS]
        if only and version not in only:
            continue
        tags = [w for w in words if w not in VERSIONS]
        if cell["markdown"]:
            lines = [re.sub(r"^# ?", "", x) for x in cell["lines"]]
        else:
            lines = [code_line(x, version) for x in cell["lines"]]
        text = "\n".join(lines).strip("\n")
        source = config if TAG in tags else text.splitlines(keepends=True)
        new = {"cell_type": "markdown" if cell["markdown"] else "code",
               "id": f"{path.stem.lower()}-{len(out) + 1:02d}",
               "metadata": {"tags": tags} if tags else {}}
        if not cell["markdown"]:
            new.update(execution_count=None, outputs=[])
        new["source"] = source
        out.append(new)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def target(path: Path, version: str) -> Path:
    if path.stem.startswith("catch-up"):
        return ROOT / "notebooks" / "catch-up" / f"{path.stem}.ipynb"
    folder = "solutions" if version == "solution" else f"m{path.stem[1]}"
    return ROOT / "notebooks" / folder / f"{path.stem}.ipynb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.environ.get("QUARTO_PROFILE", "dev"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    config = cell_source(read_profile(a.profile))
    stale = []
    for path in sorted(SRC.glob("[!_]*.py")):
        for version in VERSIONS if path.stem.startswith("M") else VERSIONS[1:]:
            nb = target(path, version)
            text = json.dumps(build(path, version, config), indent=1, ensure_ascii=False) + "\n"
            if not nb.exists() or nb.read_text(encoding="utf-8") != text:
                stale.append(nb)
                if not a.check:
                    nb.parent.mkdir(parents=True, exist_ok=True)
                    nb.write_text(text, encoding="utf-8")
    for nb in stale:
        print(f"{'STALE' if a.check else 'WRITTEN'}: {nb.relative_to(ROOT)}")
    sys.exit(1 if a.check and stale else 0)


if __name__ == "__main__":
    main()
