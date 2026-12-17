# Changelog

All notable changes to `rgdesc` are documented in this file.

## [0.1.3] - 2026-12-17

### Added

- Parameter-free Oracle Approximating Shrinkage (`oas_shrinkage` and `PullbackConfig::oas`, selected when `damping == 0.0`) in `regularized_pullback`.
- OmniPotentRPC brand identity (`branding/logo/`), favicons, OpenGraph card (`og-card.png`), structured JSON-LD metadata, and Shibuya theme hero polish for `https://rgdesc.rgoswami.me`.

### Changed

- Upgrade `rgsafemath-core` to crates.io release `=0.6.0` (removing the git pin so `cargo publish` resolves cleanly from the registry).
- Replace hard-coded numerical tolerances in `analysis.rs` with IEEE-754 `f64::EPSILON`-derived bounds and the exact normal MAD consistency factor (`1 / Phi^{-1}(3/4)`).
- Align `CMakeLists.txt`, `CITATION.cff`, `include/rgdesc_version.h`, and `python/rgdesc/__init__.py` version metadata with workspace release `0.1.3`.

## [0.1.2] - 2026-12-16

### Changed

- Accumulate constrained pullback Gram products, descriptor analysis reductions, and Steinhardt $Q_\ell$ norms with `rgsafemath-core` 0.2.0 compensated `dot2`/`Sum2` arithmetic.
- Align workspace and Python binding MSRV to Rust 1.89 and pin `rgsafemath-core` 0.2.0 by release commit.

### Fixed

- Add adaptive diagonal jitter fallback in `regularized_pullback` Cholesky solves for rank-deficient Jacobian blocks.
- Activate a Python virtual environment before `maturin develop` in GitHub Actions CI.

## [0.1.1] - 2026-12-14

### Fixed

- Resolve `rgconf` (`0.3.0`, `capnp-wire`) directly from crates.io rather than a sibling checkout path so standalone CI, docs, and `cargo publish` succeed everywhere.
- Install `capnproto` in GitHub Actions CI/docs workflows and run Doxygen/Sphinx from the `docs/` directory layout.

## [0.1.0] - 2026-12-14

### Added

- `rgdesc-core`: pure-Rust differentiable atomistic structural descriptors with analytic Jacobians, JVP/VJP, and periodic/triclinic neighbor lists via `minimage` and `linkcell`:
  - SOAP power spectrum (real spherical harmonics, GTO/polynomial radial bases, cutoff smoothing, species-resolved and auto-scale normalization).
  - ACE (\(\nu=3\)) body-ordered invariants.
  - Pair descriptors (inverse distance, Morse-transformed pair, chiral pair).
  - Steinhardt \(Q_\ell\) and \(\bar{Q}_\ell\) local bond-orientational order parameters.
  - Descriptor analysis: active-atom deviation, descriptor-to-Cartesian constrained Gauss-Newton/Tikhonov pullback solver, and external descriptor provider trait.
  - Dyadic-prescaled Strassen-Winograd fast GEMM over `faer` and optional nightly LLVM Enzyme (`std::autodiff`) feature support.
- `rgdesc-conf`: single-source Cap'n Proto binary wire bridge consuming `rgconf` (`--features capnp-wire`, `rgconf::descriptor_capnp`) with zero INI/JSON string parsing over FFI.
- `rgdesc-capi`: stable C11 ABI (`include/rgdesc.h`), C++20 RAII wrapper (`include/rgdesc.hpp`), DLPack header (`include/dlpack/dlpack.h`), `cargo-c` / `pkg-config` (`rgdesc.pc`), Meson, and CMake build support, including `rgdesc_plan_from_capnp` and `rgdesc_soap_config_to_capnp`.
- Fortran 2008 bindings (`fortran/src/rgdesc_ffi.f90`, `fortran/src/rgdesc.f90`, `fpm` + Meson).
- Python bindings (`crates/rgdesc-python`, `python/rgdesc/__init__.py`) via PyO3/maturin (`abi3-py310`), NumPy, DLPack, optional ASE interop, and `Plan.from_capnp` / `plan.to_capnp`.
- `rgdesc-metatensor`: optional `featomic` differential parity oracle and `metatensor` adapter.
- Diátaxis Org-mode documentation (`docs/orgmode/`), Sphinx, Doxygen, FORD, and LLM documentation (`docs/llms.txt`, `docs/llms-full.txt`).
