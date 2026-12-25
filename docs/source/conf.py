"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = [
    "sphinxcontrib_rust",
    "sphinx_rustdoc_postprocess",
    "sphinx_ookcite",
    "meerkat.sphinx_site",
]

rust_crates = {
    "rgdesc_core": "../../crates/rgdesc-core",
    "rgdesc_conf": "../../crates/rgdesc-conf",
    "rgdesc_metatensor": "../../crates/rgdesc-metatensor",
}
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

html_theme_options = {"accent_color": "gold", "color_mode": "dark"}

# The pages that Doxygen, FORD and rustdoc write.
meerkat_api_pages = {
    "c-api": "docs/_build/doxygen/html",
    "fortran": "docs/_build/ford",
    "rustdoc": "target/doc",
}

meerkat_nav_links = [
    {
        "title": "API",
        "children": [
            {
                "title": "Rust API (rustdoc)",
                "url": "rustdoc/rgdesc_core/index.html",
                "summary": "The crates rgdesc-core, rgdesc-conf and rgdesc-metatensor",
                "resource": True,
            },
            {
                "title": "C and C++20 API (Doxygen)",
                "url": "c-api/index.html",
                "summary": "The C ABI in rgdesc.h and the C++20 wrapper in rgdesc.hpp",
                "resource": True,
            },
            {
                "title": "Fortran API (FORD)",
                "url": "fortran/index.html",
                "summary": "The iso_c_binding interface and the Fortran module",
                "resource": True,
            },
        ],
    },
]
