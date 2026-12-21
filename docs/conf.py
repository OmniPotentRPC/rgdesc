"""Sphinx configuration for the rgdesc documentation site."""

from __future__ import annotations

import json
import os
import re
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
    "rgmin": ("https://rgmin.rgoswami.me", None),
    "rgsaddle": ("https://rgsaddle.rgoswami.me", None),
    "rgsafemath": ("https://rgsafemath.rgoswami.me", None),
    "rgconf": ("https://rgconf.rgoswami.me", None),
    "eon": ("https://eondocs.org", None),
}

# -- HTML output (Shibuya theme) ---------------------------------------------
html_theme = "shibuya"
html_title = "rgdesc"
html_baseurl = "https://rgdesc.rgoswami.me/"
sitemap_url_scheme = "{link}"
sitemap_excludes = ["search.html", "genindex.html"]

html_static_path = ["source/_static"]
html_css_files = ["custom.css"]
html_favicon = "source/_static/favicon.svg"
html_extra_path = [
    str(p)
    for p in (_DOCS_DIR / "robots.txt", _DOCS_DIR / "llms.txt", _DOCS_DIR / "llms-full.txt")
    if p.exists()
]

_SITE_ORIGIN = "https://rgdesc.rgoswami.me/"
_DESCRIPTION_LIMIT = 155
_DEFAULT_DESCRIPTION = (
    "Pure-Rust differentiable descriptors (SOAP, ACE, Morse, Steinhardt) with "
    "exact 1st/2nd-order AD, Levi-Civita pullback geometry, and rgsafemath numerics."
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
                    "url": "https://rgconf.rgoswami.me",
                    "summary": "Canonical Cap'n Proto configuration schemas and profile adapters",
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me",
                    "summary": "C ABI for embedding OpenCPMD with Cap'n Proto parameters",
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
                    "title": "scimap",
                    "url": "https://scimap.rgoswami.me",
                    "summary": "Live scientific software dependency cross-section across the ecosystem",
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


_PUNCT_TO_ASCII = str.maketrans(
    {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00a0": " ",
        "\u2212": "-",
    }
)

_DANGLING_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "such",
    "than",
    "the",
    "to",
    "with",
}

# Grounded in docs/orgmode/explanation/architecture_and_math.org.
_ARCHITECTURE_FAQ = (
    (
        "How does rgdesc achieve zero-CMake, zero-libtorch exact analytic first- and second-order derivatives?",
        "rgdesc-core is written in pure Rust directly on minimage (free, "
        "orthorhombic, triclinic, slab, and wire PBC), linkcell (CSR neighbor "
        "lists), and rgsafemath-core 0.10.1 (dot2, Sum2, blue_norm2, "
        "mgs2_reorthogonalize, ruiz_equilibrate, ozaki2_gemm, angle_rad, "
        "unit_roundoff). Instead of polar-angle spherical harmonics or "
        "reverse-mode tensor tape engines, it evaluates pole-free Cartesian "
        "homogeneous solid harmonics and propagates first-order dual 1-jets "
        "(real_spherical_harmonics_and_grad_jet) with exact radial and cutoff "
        "second derivatives, computing dense Jacobians, sparse per-atom "
        "support blocks, JVP/VJP, directional_second_derivative, and adjoint "
        "weighted_hessian_vec in O(single eval) time across SOAP, ACE (nu=3), "
        "Morse-pair, inverse-distance, pair-angular-chiral, and Steinhardt "
        "descriptors.",
    ),
    (
        "What does the Exact Isometric Graph Immersion Theorem provide for Levi-Civita geometry without magic constants?",
        "Treating Phi_tilde(x) = (W^(1/2) Phi(x), sqrt(lambda) x) as an exact "
        "isometric immersion of the constrained horizontal subspace "
        "(H, G_lambda) into flat R^(D + 3N) induces "
        "G_lambda = J_Z^T W J_Z + lambda I_k identically, with parameter-free "
        "closed-form OAS shrinkage when damping == 0.0 and every numerical "
        "tolerance derived from IEEE-754 unit_roundoff = 2^-53. Tangential and "
        "normal splitting of ambient Euclidean derivatives gives exact "
        "Levi-Civita Christoffel contractions, second-order and "
        "curvature-adaptive geodesic retractions, first-order parallel "
        "transport, matrix-free Riemannian gradients and Hessian-vector "
        "products, Riemannian Newton-CG, Gauss second fundamental form normal "
        "curvature, and exact Gauss-equation sectional, Ricci, and scalar "
        "curvatures with zero approximations.",
    ),
    (
        "How does rgdesc integrate across the scimap.rgoswami.me scientific software stack?",
        "rgdesc is the unified structural-chart and Riemannian-geometry layer "
        "of scimap.rgoswami.me: rgsafemath supplies 106-bit compensated "
        "reductions, MGS2, Ruiz equilibration, and Ozaki Scheme II certified "
        "Gram kernels; rgmin consumes PullbackMetric (riemannian_gradient, "
        "riemannian_hvp, riemannian_newton_cg, geodesic_retraction, "
        "parallel_transport) for intrinsic manifold optimization; rgsaddle "
        "drives descriptor-space NEB, geodesic interpolation, minimum-mode "
        "following, and IRC; gpridge consumes sparse SOAP environments, "
        "InverseDistanceDescriptor, and SHA-256 DescriptorDigest keys for GP "
        "surrogates; landfold uses DescriptorDigest, DECAF leader_cluster, "
        "and normal/sectional/Ricci/scalar curvature diagnostics to detect "
        "chart folding; amsel uses auto-r_nn SOAP and Wilson-Hilferty "
        "select_active_atoms; and anneal uses PairAngularChiralDescriptor, "
        "SpeciesLeftover, and leader_cluster for structural diversity sampling.",
    ),
)


def _ascii_text(text: str) -> str:
    """Collapse whitespace and keep the description in ASCII."""
    text = text.translate(_PUNCT_TO_ASCII)
    text = "".join(ch if ord(ch) < 128 else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def _tidy_clip(window: str) -> str:
    """Drop an open parenthetical and a trailing function word."""
    if window.count("(") > window.count(")"):
        cut = window.rfind("(")
        if cut >= 40:
            window = window[:cut]
    window = window.rstrip(" ,;:-")
    words = window.split(" ")
    while len(words) > 6 and words[-1].strip(" ,;:").casefold() in _DANGLING_WORDS:
        words.pop()
    return " ".join(words).rstrip(" ,;:-")


def _clip_description(text: str, limit: int = _DESCRIPTION_LIMIT) -> str:
    """Clip on a sentence boundary, else on a word boundary."""
    text = _ascii_text(text)
    if len(text) <= limit:
        return text
    window = text[:limit]
    sentence_at = -1
    for idx, ch in enumerate(window):
        if ch in ".!?" and idx >= 40:
            nxt = window[idx + 1] if idx + 1 < len(window) else " "
            if nxt.isspace() or idx + 1 == len(window):
                sentence_at = idx
    if sentence_at >= 40:
        return _tidy_clip(window[: sentence_at + 1].strip())
    space = window.rfind(" ")
    if space >= 40:
        return _tidy_clip(window[:space])
    return _tidy_clip(window)


def _is_boilerplate(text: str) -> bool:
    folded = text.casefold()
    if not folded:
        return False
    if folded == _ascii_text(_DEFAULT_DESCRIPTION).casefold():
        return True
    markers = (
        "rgdesc: pure-rust differentiable atomistic structural descriptors",
        "pure-rust differentiable descriptors (soap, ace, morse, steinhardt)",
    )
    return any(folded.startswith(marker) for marker in markers)


def _meta_description(context: dict) -> str:
    meta = context.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        context["meta"] = meta
    raw = meta.get("description", "")
    if isinstance(raw, (list, tuple)):
        raw = " ".join(str(part) for part in raw)
    return _ascii_text(str(raw))


def _first_paragraph(doctree) -> str:
    if doctree is None:
        return ""
    from docutils import nodes

    paragraphs = (
        doctree.findall(nodes.paragraph)
        if hasattr(doctree, "findall")
        else doctree.traverse(nodes.paragraph)
    )
    for node in paragraphs:
        parent = getattr(node, "parent", None)
        if parent is not None and parent.__class__.__name__ in {
            "caption",
            "legend",
            "list_item",
            "topic",
        }:
            continue
        text = _ascii_text(node.astext())
        if len(text) < 40 or len(text.split()) < 6:
            continue
        return text
    return ""


def _software_jsonld() -> str:
    payload = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "rgdesc",
        "version": release,
        "description": _DEFAULT_DESCRIPTION,
        "codeRepository": "https://github.com/OmniPotentRPC/rgdesc",
        "url": "https://rgdesc.rgoswami.me",
        "license": "https://opensource.org/licenses/MIT",
        "programmingLanguage": ["Rust", "C", "C++", "Fortran", "Python"],
        "author": {
            "@type": "Person",
            "@id": "https://research.rgoswami.me/#person",
            "name": "Rohit Goswami",
            "url": "https://research.rgoswami.me/",
            "sameAs": [
                "https://orcid.org/0000-0002-2393-8056",
                "https://github.com/HaoZeke",
                "https://rgoswami.me/",
            ],
        },
    }
    return json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")


def _faq_jsonld() -> str:
    payload = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": question,
                "acceptedAnswer": {"@type": "Answer", "text": answer},
            }
            for question, answer in _ARCHITECTURE_FAQ
        ],
    }
    return json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")


def _inject_seo_context(app, pagename, templatename, context, doctree) -> None:
    """Set canonical URL, clipped ASCII description, and structured JSON-LD."""
    del app, templatename
    if pagename == "index":
        canonical = _SITE_ORIGIN
    else:
        canonical = f"{_SITE_ORIGIN}{pagename}.html"
    paragraph = _first_paragraph(doctree)
    meta_desc = _meta_description(context)
    if paragraph and (not meta_desc or (pagename != "index" and _is_boilerplate(meta_desc))):
        chosen = paragraph
    elif meta_desc:
        chosen = meta_desc
    elif paragraph:
        chosen = paragraph
    else:
        chosen = _DEFAULT_DESCRIPTION
    description = _clip_description(chosen) or _clip_description(_DEFAULT_DESCRIPTION)
    meta = context.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        context["meta"] = meta
    meta["description"] = description
    meta["canonical_url"] = canonical
    context["rgdesc_description"] = description
    context["rgdesc_canonical_url"] = canonical
    if pagename == "index":
        context["rgdesc_jsonld"] = _software_jsonld()
    elif pagename == "explanation/architecture_and_math":
        context["rgdesc_jsonld"] = _faq_jsonld()


def _edit_org_source(app, pagename, templatename, context, doctree) -> None:
    """Point 'Edit this page' to the Org-mode source rather than generated RST."""
    del app, templatename, doctree
    org = _DOCS_DIR / "orgmode" / f"{pagename}.org"
    if not org.is_file():
        context["edit_source_link"] = lambda filename: None
        return
    url = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
        f"{pagename}.org"
    )
    context["edit_source_link"] = lambda filename: url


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
    app.connect("html-page-context", _edit_org_source, priority=900)
    app.connect("build-finished", _sync_llms_files)
