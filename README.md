# rgdesc

Pure-Rust differentiable atomistic structural descriptors and analytic Jacobians for the OmniPotentRPC and LODE scientific stack.

## Features

- **Zero CMake / zero libtorch core**: built directly on `minimage` (triclinic, slab, wire, and open boundary conditions) and `linkcell` (CSR cutoff neighbour lists).
- **Descriptor families with exact analytic derivatives**:
  - **SOAP** (\(\nu=2\) power spectrum): real Cartesian spherical harmonics, GTO / Chebyshev / spherical Bessel radial bases, shifted-cosine and \(C^2\) polynomial smooth cutoffs, species-resolved and species-agnostic channels, scale-invariant auto-\(r_{\mathrm{nn}}\) option, contractive \(L_2\) normalization.
  - **ACE** (\(\nu=3\) bispectrum / \(\lambda\)-SOAP): cached sparse Wigner-3j contractions with periodic MIC and analytic Jacobians.
  - **Pair & geometric**: inverse interatomic distances (\(1/r\), moving-moving + moving-frozen pair scheme), Morse pair coordinates, pair radial distributions, 3-body angular spectra, chiral moments.
  - **Order parameters**: differentiable smooth and Voronoi-weighted Steinhardt \(q_l, \bar{q}_l, w_l\), tetrahedral order \(q\), LSI, and \(F_4\).
  - **Analysis & pullback**: Wilson-Hilferty / Parseval / LOCO bootstrap active-atom selection, DECAF leader clustering, and constrained weighted Tikhonov Jacobian pullback \((J^T W J + \lambda I)^{-1} J^T W \Delta p\).
- **Three derivative granularities**: dense `[D, 3 N_mov]` Jacobians, sparse per-atom support blocks (for GP surrogates), and matrix-free JVP/VJP operators.
- **Canonical schema identity**: every descriptor configuration computes a SHA-256 `DescriptorDigest` for reproducible catalogs and provenance.
- **Multi-language bindings**:
  - **Rust** (`rgdesc-core`, `rgdesc-conf`, optional `rgdesc-metatensor`)
  - **C ABI** (`include/rgdesc.h`, `cargo-c`, `pkg-config`, Meson, CMake)
  - **C++20** (`include/rgdesc.hpp`, header-only RAII + `std::span` + optional Eigen)
  - **Fortran** (`fortran/src/rgdesc_ffi.f90` + `rgdesc.f90`, `fpm` and Meson)
  - **Python** (`PyO3`/`maturin` `abi3-py310`, NumPy, DLPack, ASE, optional `metatensor`)

## License

MIT
