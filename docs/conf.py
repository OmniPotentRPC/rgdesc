"""Sphinx configuration for the rgdesc documentation site."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

_DOCS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DOCS_DIR.parent
_CARGO = tomllib.loads((_REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
_VERSION = _CARGO["workspace"]["package"]["version"]

project = "rgdesc"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
version = _VERSION
release = _VERSION

extensions = [
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
]

# Prefer native Org-mode parsing when orgmunge is installed; otherwise Sphinx
# builds from the ox-rst exported tree under docs/source (see docs/export.el).
try:
    import orgmunge  # noqa: F401

    extensions.append("orgmunge.sphinx")
    source_suffix = {
        ".rst": "restructuredtext",
        ".org": "org",
    }
except ImportError:
    source_suffix = {
        ".rst": "restructuredtext",
    }

try:
    import myst_parser  # noqa: F401

    extensions.append("myst_parser")
    source_suffix[".md"] = "markdown"
except ImportError:
    pass

try:
    import sphinxcontrib_rust  # noqa: F401
    import sphinx_rustdoc_postprocess  # noqa: F401

    extensions.extend(["sphinxcontrib_rust", "sphinx_rustdoc_postprocess"])
except ImportError:
    pass

try:
    import sphinx_sitemap  # noqa: F401

    extensions.append("sphinx_sitemap")
except ImportError:
    pass

templates_path = ["source/_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "ford.md",
    "doxyYoda",
    "doxygen-html",
    "doxygen-xml",
]

# -- sphinxcontrib-rust & sphinx-rustdoc-postprocess -------------------------
rust_crates = {
    "rgdesc_core": str(_REPO_ROOT / "crates" / "rgdesc-core"),
    "rgdesc_conf": str(_REPO_ROOT / "crates" / "rgdesc-conf"),
    "rgdesc_metatensor": str(_REPO_ROOT / "crates" / "rgdesc-metatensor"),
}
rust_doc_dir = str(_DOCS_DIR / "source" / "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API
--------

.. toctree::
   :maxdepth: 2

   ../crates/rgdesc_core/lib
   ../crates/rgdesc_conf/lib
   ../crates/rgdesc_metatensor/lib
"""

# -- Intersphinx -------------------------------------------------------------
intersphinx_timeout = 5
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "rgpot": ("https://rgpot.rgoswami.me", None),
    "rgsaddle": ("https://rgsaddle.rgoswami.me", None),
    "rgsafemath": ("https://rgsafemath.rgoswami.me", None),
    "eon": ("https://eondocs.org", None),
}

# -- HTML output (Shibuya theme) ---------------------------------------------
html_theme = "shibuya"
html_title = "rgdesc"
html_baseurl = "https://rgdesc.rgoswami.me/"
sitemap_url_scheme = "{link}"

html_static_path = ["source/_static"]
html_css_files = ["custom.css"]
html_favicon = "source/_static/favicon.svg"
html_extra_path = [
    str(p)
    for p in (_DOCS_DIR / "robots.txt", _DOCS_DIR / "llms.txt", _DOCS_DIR / "llms-full.txt")
    if p.exists()
]

_DEFAULT_DESCRIPTION = (
    "rgdesc: Pure-Rust differentiable atomistic structural descriptors (SOAP, ACE, "
    "Morse-pair, Steinhardt) with exact analytic Jacobians, sparse support blocks, "
    "JVP/VJP operators, and constrained OAS/Tikhonov Riemannian pullback across "
    "Rust, C, C++20, Fortran, and Python."
)

html_context = {
    "source_type": "github",
    "source_user": "OmniPotentRPC",
    "source_repo": "rgdesc",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_theme_options = {
    "light_logo": "_static/nav-logo-light.svg",
    "dark_logo": "_static/nav-logo-dark.svg",
    "accent_color": "gold",
    "color_mode": "dark",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "github_url": "https://github.com/OmniPotentRPC/rgdesc",
    "nav_links": [
        {"title": "Tutorials", "url": "tutorials/getting_started_rust"},
        {"title": "How-to", "url": "howto/periodic_slabs_and_triclinic"},
        {"title": "Reference", "url": "reference/descriptors"},
        {"title": "Explanation", "url": "explanation/architecture_and_math"},
        {
            "title": "API",
            "children": [
                {
                    "title": "Rust API (rustdoc)",
                    "url": "https://rgdesc.rgoswami.me/rustdoc/rgdesc_core/",
                    "summary": "Generated rustdoc for rgdesc-core, rgdesc-conf, and rgdesc-metatensor",
                    "external": True,
                },
                {
                    "title": "C / C++20 API (Doxygen)",
                    "url": "https://rgdesc.rgoswami.me/c-api/",
                    "summary": "Stable C ABI v1.0 (rgdesc.h) and header-only C++20 wrapper (rgdesc.hpp)",
                    "external": True,
                },
                {
                    "title": "Fortran API (FORD)",
                    "url": "https://rgdesc.rgoswami.me/fortran/",
                    "summary": "iso_c_binding interface (rgdesc_ffi.f90) and idiomatic Fortran module (rgdesc.f90)",
                    "external": True,
                },
            ],
        },
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me",
                    "summary": "Certified compensated reductions, dd64 arithmetic, and Ozaki GEMM",
                },
                {
                    "title": "rgsaddle",
                    "url": "https://rgsaddle.rgoswami.me",
                    "summary": "Band, minimum-mode, and IRC saddle sessions over rgmin",
                },
                {
                    "title": "rgmin",
                    "url": "https://rgmin.rgoswami.me",
                    "summary": "Local Euclidean and Riemannian optimization over eindir objectives",
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me",
                    "summary": "Gaussian-process surrogate acceleration for saddle search",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                },
                {
                    "title": "rgconf",
                    "url": "https://github.com/OmniPotentRPC/rgconf",
                    "summary": "Canonical Cap'n Proto configuration schemas and profile adapters",
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Long-timescale dynamics and saddle-point search",
                },
                {
                    "title": "minimage",
                    "url": "https://lode-org.github.io/minimage",
                    "summary": "Minimum-image convention on general parallelepipeds",
                },
                {
                    "title": "linkcell",
                    "url": "https://docs.rs/linkcell",
                    "summary": "Periodic linked-cell cutoff and k-nearest neighbour search",
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me",
                    "summary": "Publication-grade potential-energy and descriptor plotting",
                },
                {
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me",
                    "summary": "Publications, open-source software, and research notes",
                },
            ],
        },
    ],
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

# Allow DOI registry handles without triggering publisher bot-blocks in linkcheck.
linkcheck_ignore = [
    r"https://doi\.org/.*",
    r"https://rgdesc\.rgoswami\.me/(rustdoc|c-api|fortran)/.*",
]


def _inject_seo_context(app, pagename, templatename, context, doctree) -> None:
    """Populate canonical URL, meta description, and Org edit links per page."""
    canonical = f"{html_baseurl}{'' if pagename == 'index' else pagename + '.html'}"
    context["rgdesc_canonical_url"] = canonical
    context["rgdesc_description"] = _DEFAULT_DESCRIPTION
    org_file = _DOCS_DIR / "orgmode" / f"{pagename}.org"
    if org_file.exists():
        context["page_source_suffix"] = ".org"


def _sync_llms_files(app, exception) -> None:
    """Ensure llms.txt and llms-full.txt are present in the built HTML root."""
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    for name in ("llms.txt", "llms-full.txt"):
        src = _DOCS_DIR / name
        if src.exists():
            dst = outdir / name
            if not dst.exists() or os.path.getmtime(src) > os.path.getmtime(dst):
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def setup(app) -> None:
    app.connect("html-page-context", _inject_seo_context)
    app.connect("build-finished", _sync_llms_files)
