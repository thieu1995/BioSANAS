"""Check published documentation links and gallery downloads against built HTML."""

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://biosanas.readthedocs.io/en/latest/"


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if tag == "a" and attributes.get("href"):
            self.links.add(attributes["href"])


def check_site(output: Path) -> None:
    """Resolve local links, including fragments and full links used on PyPI."""
    pages = {p.relative_to(output).as_posix(): Page(p) for p in output.rglob("*.html")}
    targets = set()
    for name, page in pages.items():
        for link in page.links:
            targets.add((name, urljoin(BASE + name, link)))
    for name in ("README.md", "examples/README.md", "CHANGELOG.md", "pyproject.toml"):
        text = (ROOT / name).read_text(encoding="utf-8")
        targets.update((name, link) for link in re.findall(re.escape(BASE) + r'[^)"\s]*', text))

    errors = []
    for source, link in sorted(targets):
        if not link.startswith(BASE):
            continue
        url = urlsplit(link.removeprefix(BASE))
        path = unquote(url.path) or "index.html"
        if not (output / path).is_file():
            errors.append(f"{source} links to missing {path}")
        elif url.fragment and path in pages and unquote(url.fragment) not in pages[path].ids:
            errors.append(f"{source} links to missing {path}#{url.fragment}")

    # Check coverage even when a script or an API entry has no incoming links.
    reference = (ROOT / "docs/reference.rst").read_text(encoding="utf-8")
    objects = re.findall(r"~(biosanas[.\w]+)", reference)
    for obj in objects:
        path = f"generated/{obj}.html"
        if path not in pages or obj not in pages[path].ids:
            errors.append(f"Missing autodoc entry for {obj}")
    scripts = sorted((ROOT / "examples").glob("*.py"))
    for script in scripts:
        path = f"auto_examples/{script.stem}.html"
        for suffix in (".py", ".ipynb"):
            filename = script.with_suffix(suffix).name
            if path not in pages or not any(h.endswith("/" + filename) for h in pages[path].links):
                errors.append(f"Missing download for {filename} on {path}")

    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Checked {len(pages)} HTML pages, {len(objects)} API objects and {len(scripts)} examples."
    )


if __name__ == "__main__":
    check_site(Path(sys.argv[1]))
