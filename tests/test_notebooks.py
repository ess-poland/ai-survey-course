"""Every course notebook runs end to end on synthetic data (CLAUDE.md 6.4, O3).

Notebooks are executed with DATA_SOURCE="synthetic". Notebooks for Module 3
Paths A and B are skipped when tagged `requires-gpu` or `requires-account`.
Student versions have gaps, so they are only checked for syntax, gaps and missing
outputs; the solution versions are executed.
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(p for p in (ROOT / "notebooks").rglob("*.ipynb") 
                   if not {"specs", ".ipynb_checkpoints"} & set(p.parts))   # Jupyter keeps copies in the latter
STUDENT = [p for p in NOTEBOOKS if re.fullmatch(r"m\d", p.parent.name)]
RUNNABLE = [p for p in NOTEBOOKS if p not in STUDENT]


def code_cells(path):
    """Code cells as text, with notebook magics replaced so that Python can parse them."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return [(re.sub(r"^(\s*)%.*$", r"\1pass", "".join(c["source"]), flags=re.M), c)
            for c in cells if c["cell_type"] == "code"]


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_runs(path, monkeypatch, tmp_path):
    nbformat = pytest.importorskip("nbformat")
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    tags = set(nb.metadata.get("tags", []))
    if tags & {"requires-gpu", "requires-account"}:
        pytest.skip("needs GPU or an external account")
    monkeypatch.setenv("COURSE_DATA_SOURCE", "synthetic")
    monkeypatch.setenv("HOME", str(tmp_path))   # project folders are created here, not in the real home folder
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()


def test_config_cell_tag():
    for path in NOTEBOOKS:
        data = json.loads(path.read_text(encoding="utf-8"))
        tags = [t for c in data["cells"] for t in c.get("metadata", {}).get("tags", [])]
        assert "course-config" in tags, f"{path}: no cell tagged course-config"


def test_notebooks_match_sources():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebooks.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("path", STUDENT, ids=lambda p: p.stem)
def test_student_version(path):
    cells = code_cells(path)
    for text, cell in cells:
        ast.parse(text)
        assert cell["outputs"] == []
    assert any("___" in text for text, _ in cells), "no gaps"
    tags = [c["metadata"].get("tags", []) for _, c in cells]
    first_gap = next(i for i, (text, _) in enumerate(cells) if "___" in text)
    assert any("gap-check" in t for t in tags[:first_gap]), "include gap-check before the first gap"
    unmarked = [x for text, _ in cells for x in text.splitlines() if "___" in x and "# FILL IN" not in x]
    assert not unmarked, unmarked
    solution = code_cells(ROOT / "notebooks" / "solutions" / path.name)
    assert not any("___" in text or "#?" in text for text, _ in solution), "gap left in the solution"


def test_install_line_matches_requirements():
    pins = set(re.findall(r"^\w[\w-]*==[\w.]+", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M))
    used = set(re.findall(r"\w[\w-]*==\d[\w.]*", (ROOT / "notebooks" / "src" / "_common.py").read_text(encoding="utf-8")))
    assert used and used <= pins, used - pins
