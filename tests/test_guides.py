"""Run the published Python examples and check GitHub links against the checkout."""

import re
import runpy
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")), ROOT / "examples/README.md"]
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))
CODE = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
REPO = "https://github.com/thieu1995/BioSANAS/"


@pytest.mark.parametrize(
    "page",
    [p for p in PAGES if CODE.search(p.read_text(encoding="utf-8"))],
    ids=lambda p: p.relative_to(ROOT).as_posix(),
)
def test_python_blocks(page, tmp_path, monkeypatch):
    # Each page is one notebook-like session. Other pages cannot supply missing imports.
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for block in CODE.findall(page.read_text(encoding="utf-8")):
        exec(compile(block, str(page), "exec"), namespace)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_annotated_scripts(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", [str(script)])
    runpy.run_path(str(script), run_name="__main__")


def test_documentation_links():
    # README uses full URLs for PyPI. Check the local target even before a PR merges.
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            path, _, anchor = unquote(link).partition("#")
            if path.startswith((REPO + "blob/main/", REPO + "tree/main/")):
                target = ROOT / path.split("/main/", 1)[1]
            elif "://" in path:
                continue
            else:
                target = page.parent / path if path else page
            assert target.exists(), (page, link)
            if anchor:
                headings = re.findall(
                    r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE
                )
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert anchor in slugs, (page, link)
    readme = PAGES[0].read_text(encoding="utf-8")
    for script in SCRIPTS:
        assert f"{REPO}blob/main/examples/{script.name}" in readme
