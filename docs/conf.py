"""Sphinx configuration of the ncmproj documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import ncmproj  # noqa: E402

project = "ncmproj"
author = "Simone Coniglio"
copyright = "2018-2026, Simone Coniglio; BSD 3-Clause license"
release = ncmproj.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "architecture/archlens", "architecture/archlens_standalone", "architecture/README.md"]

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
autosummary_generate = False
napoleon_numpy_docstring = True

html_theme = "furo" if __import__("importlib").util.find_spec("furo") else "alabaster"
html_title = f"ncmproj {release}"
html_static_path = ["_static"]
# MathJax 3 (SVG output) shipped with the site: equations render without a CDN
mathjax_path = "mathjax/tex-svg.js"
mathjax3_config = {"tex": {"tags": "none"}, "svg": {"fontCache": "global"}}
html_baseurl = "https://simoneconiglio.github.io/ncmproj/"
html_theme_options = {"source_repository": "https://github.com/SimoneConiglio/ncmproj/", "source_branch": "main", "source_directory": "docs/"} if html_theme == "furo" else {}


def _copy_archlens(app, exception):
    """Serve the interactive ArchLens report (self-contained pages) at ``archlens/``."""
    import shutil
    if exception is None and app.builder.format == "html":
        src = os.path.join(app.srcdir, "architecture", "archlens_standalone")
        shutil.copytree(src, os.path.join(app.outdir, "archlens"), dirs_exist_ok=True)


def setup(app):
    app.connect("build-finished", _copy_archlens)
