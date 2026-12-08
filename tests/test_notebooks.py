"""Generated notebooks are up to date and every code cell is valid Python (shell/magic lines aside)."""
import ast
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _python_only(src: str) -> str:
    src = re.sub(r"\\\n\s*", " ", src)                       # join shell line continuations
    return "\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", l) for l in src.split("\n"))


def test_notebook_cells_parse():
    files = sorted(glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb")))
    assert len(files) >= 3
    for f in files:
        for i, c in enumerate(json.load(open(f))["cells"]):
            if c["cell_type"] == "code":
                try:
                    ast.parse(_python_only(c["source"]))
                except SyntaxError as e:
                    raise AssertionError(f"{os.path.basename(f)} cell {i}: {e}")


def test_notebooks_match_generator(tmp_path):
    before = {f: open(f).read() for f in glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb"))}
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_notebooks.py")], check=True,
                   capture_output=True)
    after = {f: open(f).read() for f in before}
    assert before == after, "notebooks/ is stale: run python scripts/make_notebooks.py"
