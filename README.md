<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-light.svg">
    <img alt="rgdesc -- Differentiable Descriptors, 2nd-Order AD, and Riemannian Pullback Geometry" src="https://raw.githubusercontent.com/OmniPotentRPC/rgdesc/main/branding/logo/rgdesc-logo-light.svg" width="380">
  </picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/rgdesc-core"><img alt="crates.io" src="https://img.shields.io/crates/v/rgdesc-core.svg"></a>
  <a href="https://rgdesc.rgoswami.me"><img alt="Documentation" src="https://img.shields.io/badge/docs-rgdesc.rgoswami.me-f59e0b.svg"></a>
  <a href="https://github.com/OmniPotentRPC/rgdesc/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/OmniPotentRPC/rgdesc/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-indigo.svg?color=312e81"></a>
</p>

Pure-Rust differentiable atomistic structural descriptors, exact matrix-free analytic first- and second-order derivatives, and exact isometric-graph Levi-Civita Riemannian pullback geometry for the [scimap.rgoswami.me](https://scimap.rgoswami.me) scientific stack.

## Features

- **Zero CMake / zero libtorch core**: built directly on [`minimage`](https://lode-org.github.io/minimage) (triclinic, slab, wire, and open boundary conditions), [`linkcell`](https://docs.rs/linkcell) (Compressed Sparse Row (CSR) cutoff neighbour lists), and [`rgsafemath`](https://rgsafemath.rgoswami.me) 0.26.0 (`dot2`, `Sum2`, `blue_norm2`, `mgs2_reorthogonalize`, `ruiz_equilibrate`, `ozaki2_gemm`, `angle_rad`, `unit_roundoff`) with zero hardcoded magic tolerances.
- **Descriptor families with exact first- and second-order analytic derivatives**:
  - **Smooth Overlap of Atomic Positions (SOAP)** ($\nu=2$ power spectrum): real Cartesian solid harmonics with dual 1-jets, Gaussian-Type Orbital (GTO) / Chebyshev / spherical Bessel radial bases, shifted-cosine and $C^2$ polynomial smooth cutoffs, species-resolved and species-agnostic channels, homothetic auto-$r_{\mathrm{nn}}$ scaling, contractive $L_2$ normalization, sparse per-atom support blocks, and exact matrix-free second derivatives. CI compares values and first derivatives with [`featomic`](https://github.com/metatensor/featomic) 0.6.0.
  - **Atomic Cluster Expansion (ACE)** ($\nu=3$ scalar bispectrum): the descriptor uses cached sparse Clebsch-Gordan / Wigner-3j contractions with periodic Minimum Image Convention (MIC), analytic Jacobians, and exact matrix-free second derivatives across all aggregations and normalizations.
  - **Pair & geometric**: inverse interatomic distances ($1/\sqrt{r^2 + \epsilon}$, moving-moving + moving-frozen pair scheme), Zhu-Thompson-Martinez Morse pair coordinates, and `PairAngularChiralDescriptor` (smooth radial + 3-body angular + SO(3)-invariant chiral pseudoscalar moment), all supporting exact matrix-free second derivatives.
  - **Order parameters**: differentiable smooth and hard-cutoff Steinhardt $q_l, \bar{q}_l$ (2-hop Lechner-Dellago) with exact matrix-free second-order analytic derivatives, plus Errington-Debenedetti tetrahedral order $q_{\mathrm{tet}}$.
- **Structure of crystals and clusters** (`structure`): common-neighbour analysis with a fixed or an adaptive cutoff, polyhedral template matching with deviation, orientation and nearest distance, and the rings of three, four and five atoms of a cluster.
- **Structure alignment** (`rgdesc-align`, re-exported as `rgdesc_core::align`): the crate provides a rigid fit, the Root-Mean-Square Deviation (RMSD), a species-wise assignment, and a match of two clouds whose correspondence is unknown. Points are row vectors. The reference page is [Structure alignment](https://rgdesc.rgoswami.me/reference/alignment.html).
- **Four derivative granularities**:
  1. Dense `[D, 3 * n_moving]` Jacobians (`eval_with_jacobian`).
  2. Sparse per-atom moving-atom support blocks (`SoapDescriptor::eval_sparse_environments`, serving `gpridge`).
  3. Matrix-free first-order forward Jacobian-Vector Product (JVP) via `jvp` and reverse Vector-Jacobian Product (VJP) via `vjp`.
  4. Matrix-free exact second-order derivatives compute `directional_second_derivative` ($D^2\Phi(x)[u, v]$) and adjoint `weighted_hessian_vec` ($(D_v J(x))^T w$) in $O(\text{single eval})$ time via nonsingular solid-harmonic dual 1-jets (`real_spherical_harmonics_and_grad_jet`) across SOAP, ACE, Morse-pair, inverse-distance, pair-angular-chiral, and smooth Steinhardt descriptors.
- **Exact isometric-graph Levi-Civita Riemannian pullback geometry (`PullbackMetric`)**:
  - Treats $\tilde{\Phi}(x) = (W^{1/2}\Phi(x), \sqrt{\lambda}\, x)$ as an exact isometric immersion of the constrained horizontal subspace $(\mathcal{H}, G_\lambda)$ into flat $\mathbb{R}^{D + 3N}$, inducing $G_\lambda = J_Z^T W J_Z + \lambda I_k$ (with parameter-free closed-form Oracle Approximating Shrinkage (OAS) `oas_shrinkage` when `damping == 0.0` and optional Ozaki Scheme II certified Gram assembly via `certified_weighted_gram` / `GramPrecision::OzakiCertified`).
  - `PullbackMetric` computes exact Levi-Civita Christoffel contractions (`levi_civita_christoffel`, $G_\lambda \hat{\Gamma}[u, v] = J_Z^T W D^2\Phi[u_H, v_H]$), second-order geodesic retractions (`geodesic_retraction`, $R_x^{(2)}(v) = x + v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H]$), parameter-free curvature-adaptive geodesic retractions (`curvature_adaptive_geodesic_retraction`, bounding tangent steps by the exact normal curvature radius $1 / \kappa_N$ and geodesic acceleration ratio with zero magic numbers), and first-order Levi-Civita parallel transport (`parallel_transport`).
  - Matrix-free Riemannian gradient (`riemannian_gradient`), Riemannian Hessian-vector product (`riemannian_hvp`, $\operatorname{Hess}_{G_\lambda} E(x)[v_H] = Z G_\lambda^{-1} Z^T (H_E v_H - (D_{v_H} J)^T W J g_R)$), and Steihaug-Toint truncated-Newton solver (`riemannian_newton_cg`) with exact negative-curvature detection in the $G_\lambda$-inner product.
  - Exact Gauss second fundamental form (`second_fundamental_form`, $\widetilde{\mathrm{II}}(u, v) = (W^{1/2}(D^2\Phi[u_H, v_H] - J\Gamma[u_H, v_H]), -\sqrt{\lambda}\Gamma[u_H, v_H])$ with $\tilde{J}_Z^T \widetilde{\mathrm{II}} \equiv 0$), parameter-free normal/chart-fold curvature (`normal_curvature`, $\kappa_N$ / `kappa_normal`), and exact Gauss-equation intrinsic sectional, Ricci, and scalar curvatures (`sectional_curvature`, `ricci_curvature`, `scalar_curvature`).
- Constrained OAS/Tikhonov Jacobian pullback (`regularized_pullback`, `PullbackConfig::oas`) uses MGS2 nullspace reorthogonalization and Ruiz-equilibrated Cholesky (`solve_spd`), Wilson-Hilferty split-MAD active-atom selection (`select_active_atoms`), and pooled Descriptor-Clustered Atomic Features (DECAF) leader clustering (`leader_cluster`).
- **Canonical schema identity**: every descriptor configuration computes a SHA-256 `DescriptorDigest` for reproducible catalogs and provenance.
- **Multi-language bindings**:
  - **Rust** (`rgdesc-core`, `rgdesc-conf`, `rgdesc-capi`, optional `rgdesc-metatensor`)
  - **C ABI** (`include/rgdesc.h`, with 2nd-order AD and `rgdesc_pullback_metric_t` Riemannian geometry, `cargo-c`, `pkg-config`, Meson, CMake)
  - **C++20** (`include/rgdesc.hpp`, header-only Resource Acquisition Is Initialization (RAII) `Plan` + `PullbackMetric` + `std::span` + optional Eigen)
  - **Fortran 2008** (`fortran/src/rgdesc_ffi.f90` + `rgdesc.f90`: `rgdesc_system` with cells and frozen atoms, `rgdesc_plan` with dense, sparse and 2nd-order derivatives, `rgdesc_pullback_metric` with Levi-Civita Riemannian geometry, `fpm` and Meson)
  - **Python** (`PyO3`/`maturin` `abi3-py310`, NumPy, DLPack, ASE, optional `metatensor`)
- **Single-source Cap'n Proto binary wire**: cross-language configuration exchange uses `rgconf` (`--features capnp-wire`, `rgconf::descriptor_capnp::rg_desc_config`) directly with no initialization (`INI`) or JSON strings over the Foreign Function Interface (FFI).

## Ecosystem (`scimap.rgoswami.me`)

`rgdesc` is the structural-chart and Riemannian-geometry layer of the [scimap.rgoswami.me](https://scimap.rgoswami.me) ecosystem:

- [`rgsafemath`](https://rgsafemath.rgoswami.me) (0.26.0): certified compensated reductions (`dot2`, `Sum2`), overflow-free norms (`blue_norm2`), `mgs2_reorthogonalize`, `ruiz_equilibrate`, Ozaki Scheme II `ozaki2_gemm`, `angle_rad`, and `unit_roundoff`.
- [`rgmin`](https://rgmin.rgoswami.me): consumes `PullbackMetric` (`riemannian_gradient`, `riemannian_hvp`, `riemannian_newton_cg`, `geodesic_retraction`, `curvature_adaptive_geodesic_retraction`, `parallel_transport`, `normal_curvature`) for intrinsic Riemannian local optimization.
- [`rgsaddle`](https://rgsaddle.rgoswami.me): uses `SoapDescriptor`, `AceDescriptor`, `MorsePairDescriptor`, parameter-free OAS `regularized_pullback`, and `PullbackMetric` for descriptor-space Nudged Elastic Band (NEB), geodesic interpolation, minimum-mode following, and Intrinsic Reaction Coordinate (IRC) searches.
- [`gpridge`](https://gpridge.rgoswami.me): consumes `SoapDescriptor::eval_sparse_environments` (`SparseAtomEnvironments`), `InverseDistanceDescriptor` + `build_pair_scheme`, and `DescriptorDigest` keys for GP surrogate Potential Energy Surface (PES) models.
- `landfold`: uses `DescriptorDigest`, `leader_cluster`, and `PullbackMetric` normal, sectional, Ricci, and scalar curvature diagnostics to chart conformational basins and detect descriptor-chart folding across energy landscapes.
- `amsel`: uses scale-invariant auto-$r_{\mathrm{nn}}$ SOAP (`AutoScaleParams`) and `select_active_atoms` (median spectrum + Wilson-Hilferty upper split-MAD z-scores) to isolate active defect/reaction atoms.
- `anneal`: uses `regularized_pullback`, `PairAngularChiralDescriptor`, `Aggregation::SpeciesLeftover`, and DECAF `leader_cluster` for descriptor-space annealing and structural diversity sampling.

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

- User guide & tutorials: [rgdesc.rgoswami.me](https://rgdesc.rgoswami.me) (including the [Riemannian Pullback Geometry & 2nd-Order AD tutorial](https://rgdesc.rgoswami.me/tutorials/riemannian_pullback_geometry.html))
- Rust API reference: [docs.rs/rgdesc-core](https://docs.rs/rgdesc-core)
- C / C++20 API reference: [rgdesc.rgoswami.me/c-api/](https://rgdesc.rgoswami.me/c-api/)
- Fortran API reference: [rgdesc.rgoswami.me/fortran/](https://rgdesc.rgoswami.me/fortran/)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

Massachusetts Institute of Technology (MIT) license. See [LICENSE](LICENSE).
