"""Build API pages from this checkout and examples from the runnable scripts."""

import os
import sys
import tomllib
from pathlib import Path

# SciPy probes optional array backends at import time. Do this before
# autodoc installs its temporary stand-in for torch.Tensor.
import scipy.stats  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
project = "BioSANAS"
release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
version = release
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]
myst_heading_anchors = 4
myst_enable_extensions = ["dollarmath"]

# The wheel tests run the real PyTorch backend. The docs worker only needs
# signatures and docstrings from the evaluator, builder and predictor.
autodoc_mock_imports = ["torch"]
autodoc_typehints_format = "short"
autodoc_member_order = "bysource"
autosummary_generate = True
napoleon_google_docstring = False
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "within_subsection_order": "FileNameSortKey",
    "plot_gallery": False,
    "show_signature": False,
    "download_all_examples": True,
}
html_theme = "furo"
html_title = f"{project} {release}"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_static_path = ["_static"]
html_css_files = ["biosanas.css"]
html_theme_options = {
    "light_css_variables": {"color-brand-primary": "#075b61", "color-brand-content": "#00666c"},
    "dark_css_variables": {"color-brand-primary": "#64dacf", "color-brand-content": "#64dacf"},
}
