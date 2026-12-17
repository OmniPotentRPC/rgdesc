<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-light.svg">
    <img alt="rgdesc -- Differentiable Atomistic Structural Descriptors" src="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-light.svg" width="380">
  </picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/rgdesc-core"><img alt="crates.io" src="https://img.shields.io/crates/v/rgdesc-core.svg"></a>
  <a href="https://rgdesc.rgoswami.me"><img alt="Documentation" src="https://img.shields.io/badge/docs-rgdesc.rgoswami.me-f59e0b.svg"></a>
  <a href="https://github.com/OmniPotentRPC/rgdesc/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/OmniPotentRPC/rgdesc/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-indigo.svg?color=312e81"></a>
</p>

Pure-Rust differentiable atomistic structural descriptors and exact analytic Jacobians for the OmniPotentRPC and LODE scientific stack.

## Features

- **Zero CMake / zero libtorch core**: built directly on [`minimage`](https://lode-org.github.io/minimage) (triclinic, slab, wire, and open boundary conditions), [`linkcell`](https://docs.rs/linkcell) (CSR cutoff neighbour lists), and [`rgsafemath`](https://rgsafemath.rgoswami.me) (106-bit compensated `dot2`/`Sum2` Gram assembly).
- **Descriptor families with exact analytic derivatives**:
  - **SOAP** ($\nu=2$ power spectrum): real Cartesian spherical harmonics, GTO / Chebyshev / spherical Bessel radial bases, shifted-cosine and $C^2$ polynomial smooth cutoffs, species-resolved and species-agnostic channels, scale-invariant auto-$r_{\mathrm{nn}}$ option, contractive $L_2$ normalization.
  - **ACE** ($\nu=3$ bispectrum / $\lambda$-SOAP): cached sparse Wigner-3j contractions with periodic MIC and analytic Jacobians.
  - **Pair & geometric**: inverse interatomic distances ($1/r$, moving-moving + moving-frozen pair scheme), Morse pair coordinates, pair radial distributions, 3-body angular spectra, chiral moments.
  - **Order parameters**: differentiable smooth and Voronoi-weighted Steinhardt $q_l, \bar{q}_l, w_l$, tetrahedral order $q$, LSI, and $F_4$.
  - **Analysis & pullback**: Wilson-Hilferty / Parseval / LOCO bootstrap active-atom selection, DECAF leader clustering, and constrained weighted OAS/Tikhonov Jacobian pullback $(J^T W J + \lambda I)^{-1} J^T W \Delta p$ (`PullbackConfig::oas` for parameter-free Oracle Approximating Shrinkage).
- **Three derivative granularities**: dense `[D, 3 N_mov]` Jacobians, sparse per-atom support blocks (for GP surrogates), and matrix-free JVP/VJP operators.
- **Canonical schema identity**: every descriptor configuration computes a SHA-256 `DescriptorDigest` for reproducible catalogs and provenance.
- **Multi-language bindings**:
  - **Rust** (`rgdesc-core`, `rgdesc-conf`, `rgdesc-capi`, optional `rgdesc-metatensor`)
  - **C ABI** (`include/rgdesc.h`, `cargo-c`, `pkg-config`, Meson, CMake)
  - **C++20** (`include/rgdesc.hpp`, header-only RAII + `std::span` + optional Eigen)
  - **Fortran** (`fortran/src/rgdesc_ffi.f90` + `rgdesc.f90`, `fpm` and Meson)
  - **Python** (`PyO3`/`maturin` `abi3-py310`, NumPy, DLPack, ASE, optional `metatensor`)
- **Single-source Cap'n Proto binary wire**: cross-language configuration exchange uses `rgconf` (`--features capnp-wire`, `rgconf::descriptor_capnp::rg_desc_config`) directly with no INI or JSON strings over FFI.

## Install

```console
# Rust
cargo add rgdesc-core rgdesc-conf

# Python
python -m pip install rgdesc

# C / C++ / Fortran shared library + pkg-config
cargo cinstall --release -p rgdesc-capi --prefix="$HOME/.local"
```

## Documentation

- User guide & tutorials: [rgdesc.rgoswami.me](https://rgdesc.rgoswami.me)
- Rust API reference: [docs.rs/rgdesc-core](https://docs.rs/rgdesc-core)
- C / C++20 API reference: [rgdesc.rgoswami.me/c-api/](https://rgdesc.rgoswami.me/c-api/)
- Fortran API reference: [rgdesc.rgoswami.me/fortran/](https://rgdesc.rgoswami.me/fortran/)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).
