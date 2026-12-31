# Changelog

All notable changes to `rgdesc` are documented in this file.

## [Unreleased]

## [0.6.0] - 2027-01-01

### Added

- `rgdesc-align` fits one cloud of points onto another, assigns atoms
  within each species, and matches two structures whose correspondence
  is unknown.
- `rgdesc-core` re-exports the crate as `align`.
  The `par` feature of `rgdesc-core` selects the same feature here.
- Points are row vectors.
  `column_rotation` is the transpose that a column-vector caller uses.
  The default fit is rigid and proper, with scale 1 and the adaptive
  solver.
  Every RMSD comes from the placed points.
- `quaternion_to_matrix` normalises its input.
  A zero quaternion or a non-finite component returns a matrix of `NaN`.
- `MatchConfig::endpoints` ignores the cell.
  A periodic system uses `local_endpoints`.
- `Summation::Exact` keeps a non-periodic fit unchanged when both clouds
  are reordered together.
- C, C++ and Fortran export the eight alignment functions.
  The ABI minor is 4.
- Python submodule `rgdesc.align` takes NumPy arrays and raises
  `ValueError` on bad input.

### Changed

- The workspace requires `rgsafemath-core` and `rgsafemath-algo` 0.26.0.
- The workspace requires `minimage` 0.4.0 and `linkcell` 0.10.0.
  Both keep default features off.

## [0.5.4] - 2026-12-30

### Changed

- Require `rgsafemath-core` 0.25 and route production elementary math in `rgdesc-core` and `rgdesc-metatensor` through certified `rgsafemath-core` operations, guarded by `clippy::disallowed_methods`.

## [0.5.3] - 2026-12-30

### Changed

- The neighbor list uses linkcell 0.9 and minimage 0.3.6. The descriptor and solver interfaces share the wire types in rgconf 0.10.

## [0.5.2] - 2026-12-30

### Changed

- Require `rgsafemath-core` 0.20.5 and delegate outward binary64 rounding in `rgdesc_core::analysis` weighted Gram certificates to `rgsafemath_core::outward`.

### Fixed

- Repaired weighted Gram certificate packing error bounds and mirroring overflow handling in `rgdesc_core::analysis`.

## [0.5.1] - 2026-12-30

### Fixed

- The Rust tutorials build with the 0.5 descriptor crates. The pullback example uses the same versions of eindir, readcon and rgsafemath as the library.

## [0.5.0] - 2026-12-30

### Changed

- The optional pullback objective uses the objective layout of `eindir-core` 0.8.1. Rebuild code that passes an objective across the Rust interface.
- The descriptor and its Python binding use `rgsafemath-core` 0.20.3. The configuration reader uses `rgconf` 0.10 and the structure reader uses `readcon-core` 0.27.4.
- Building the workspace requires Rust 1.91.1 or newer.

### Fixed

- The wheel workflow builds the Linux and Intel macOS distributions with the pinned build tools.
- The reference manual resolves links to Fortran results and wraps long signatures and metadata on narrow screens.

## [0.4.5] - 2026-12-25

### Changed

- Build, release, policy, and documentation workflows call the pinned shared definitions in `stackhands/.github` `v0.1.0`, and `scripts/meson_cargo_build.py` tracks the shared Meson-Cargo helper.
- The manual builds with `meerkat` 0.10.1 using a locked `pixi.lock`, splits the FORD Fortran reference into its own environment, and serves the Rust API documentation from `rustdoc`.
- Workspace and Python binding lock files and shared lint rules are tracked, alongside `CONTRIBUTING.md`.

## [0.4.4] - 2026-12-24

### Changed

- `rgdesc-core` accepts `rgsafemath-core` 0.12 beside 0.11, so a program that uses the newer version needs only one copy of it. Descriptor values, Jacobians, products with the Jacobian, pullback metrics and curvatures keep every bit.

## [0.4.3] - 2026-12-24

### Added

- Rust: the module `structure` says which atoms of a cluster, wire, slab or crystal are face-centred cubic, hexagonal close packed, body-centred cubic, simple cubic or the centre of an icosahedron. `common_neighbor_analysis` and `adaptive_common_neighbor_analysis` decide by the bonds around an atom, with one cutoff or a cutoff for every atom, and give the signature of every bond. `polyhedral_template_matching` compares the neighbours with ideal structures; it also gives the deviation, the orientation and the distance of the nearest neighbours. `ring_census` counts the rings of three, four and five atoms of a cluster.
- C and C++: `rgdesc_structure_cna`, `rgdesc_structure_adaptive_cna`, `rgdesc_structure_ptm` and `rgdesc_structure_rings` give the results of the module `structure`. The classes are the values of `rgdesc_structure_class_t`, and `rgdesc_cna_free` releases the bonds in `rgdesc_cna_t`. In `rgdesc.hpp` the functions have the names of the Rust module. ABI minor is 3.
- Fortran: `rgdesc_common_neighbor_analysis`, `rgdesc_adaptive_common_neighbor_analysis`, `rgdesc_polyhedral_template_matching` and `rgdesc_ring_census` classify the atoms of a `rgdesc_system`. The result types `rgdesc_common_neighbors` and `rgdesc_template_matches` hold allocatable arrays, and indices start at 1.
- Python: `common_neighbor_analysis`, `adaptive_common_neighbor_analysis`, `polyhedral_template_matching` and `ring_census` take positions with an optional cell and periodic directions. They return the named tuples `CommonNeighbors`, `TemplateMatches` and `RingCensus` with NumPy arrays. `StructureClass` names the classes.
- Rust: `nearest_neighbor_list` gives the `count` nearest neighbours of every atom, for clusters, wires, slabs and crystals. Every periodic image counts as a neighbour of its own, so the cell may be smaller than the neighbourhood.

## [0.4.2] - 2026-12-23

### Added

- Fortran: `rgdesc_system` holds atoms with an orthorhombic or triclinic cell, its periodic directions and frozen atoms. Every method of `rgdesc_plan` and `rgdesc_pullback_metric` that depends on the atoms accepts it in place of the positions. Until now these methods evaluated atoms in free space only, and a cell or frozen atoms needed the C structures. Calls with positions work as before.
- Fortran: `eval_sparse` with the result type `rgdesc_sparse_environments`, `init_pair_angular_chiral`, `init_from_capnp` and `digest_hex` of `rgdesc_plan`, and the procedures `rgdesc_find_active_atoms`, `rgdesc_soap_to_capnp` and `rgdesc_error_message`. `rgdesc_solve_pullback` accepts `weights`, `frozen_mask` and `remove_translation`. Module `rgdesc_ffi` declares every function of `rgdesc.h`.
- Rust: `NeighborExpansion` expands the neighbours of an atom in radial functions and real spherical harmonics, with first and second derivatives. It is the sum that SOAP and ACE are built on. A caller adds one neighbour at a time and so uses its own neighbour list, periodic images and weights; the trait `RadialFunctions` takes radial functions other than those of `RadialBasis`.

### Changed

- SOAP and ACE compute their coefficients with `NeighborExpansion`. Values, Jacobians, products with the Jacobian and its transpose, values per atom and sparse environments keep every bit, and so does `weighted_hessian_vec` of SOAP. `weighted_hessian_vec` of ACE and `directional_second_derivative` of both round differently, by at most 2e-14 of the largest entry. The exception is a spectrum of unit length whose atoms have neighbours only at the very edge of the cutoff: at 3.995 of a cutoff of 4.0 the terms of the second derivative cancel, and the numbers differ by up to 2e-9. The two orders of the directions already disagreed by 7e-9 there in 0.4.1.

### Fixed

- C++: `system_from_eigen` could give wrong coordinates without an error. For a column-major matrix or an expression such as `2.0 * positions` the view pointed into a copy that is gone after the statement, so a later evaluation read freed memory; both no longer compile. For three columns of a wider matrix the view also read the columns between them; this now throws `RGDESC_ERR_INVALID_GEOMETRY`. An `N x 3` row-major matrix, consecutive rows of one and the transpose of a `3 x N` column-major matrix are viewed as before.
- C++: the Eigen helpers of `rgdesc.hpp` are present with Eigen 5, whose include guard has another name than that of Eigen 3.4.
- Three Rust and C++ examples of the documentation. The provider without a Jacobian used a function after its move, the bridges to eindir and readcon did not name these two crates as dependencies, and the C++ code that writes a configuration message with `libcapnp` was a fragment without the commands that generate its header. The programs of all pages, in Rust, C, C++, Fortran and Python, are now compiled and run with the tests.
- The Fortran example of the tutorial for C, C++ and Fortran used types and methods that the modules do not have. It now compiles and shows a molecule, a crystal with a frozen atom, and sparse derivatives. The `fpm` dependency on the page is the directory `fortran/` of a checkout; the `git` form it had before fails, because `fpm` looks for its manifest at the root of the repository.

## [0.4.1] - 2026-12-23

### Fixed

- **Values change:** the chiral moment, the last feature of `PairAngularChiralDescriptor` with `include_chiral`, sums over all neighbours of an atom. Up to 0.4.0 it stopped after the first eight of the neighbour list. The value and its derivatives change for every system in which an atom has more than eight neighbours within the cutoff; there the old value also depended on the order in which the atoms were listed. With at most eight neighbours per atom only the last bits can differ. The digest changes with the definition: the schema version is 2 for every plan with `include_chiral`, so stored digests of such plans do not match those of 0.4.0. Without `include_chiral` nothing changes. The cost of the moment grows linearly with the number of neighbours, no longer with its cube.
- The Fortran type-bound procedures accept array sections with a stride. In 0.4.0 the C library read a section of `positions` from a copy that was already freed, and a section of `atomic_numbers`, `weights` or `frozen_mask` as if it had no gaps, so the results were wrong without an error. Packed arrays gave right results. `positions` without three rows, `atomic_numbers` that do not match the number of atoms and `desired` of the wrong length are now refused with `RGDESC_ERR_DIM_MISMATCH`, and `dim` returns 0 on an error.

### Added

- `rgdesc_eval_sparse` and `rgdesc_sparse_free` in C, `Plan::eval_sparse` in C++, `Plan.eval_sparse` in Python and `eval_sparse_environments` in the trait `Descriptor` give the features of every atom with their derivatives as sparse blocks. Until now only the Rust type `SoapDescriptor` had them. SOAP plans implement them, the other families refuse. `SparseAtomEnvironments::into_packed` gives the blocks of all atoms in one array. ABI minor is 2.
- `rgdesc_plan_create_pair_angular_chiral` in C and `Plan::pair_angular_chiral` in C++ create plans for the pair, angular and chiral features, which only Rust and Python could create.

### Changed

- `rgdesc-conf` accepts `rgconf` 0.6 and 0.7. Both have the same schema for a descriptor configuration, so messages and plans do not change. `rgdesc_conf::descriptor_capnp` is the module of the version that the lock file of a program has.

## [0.4.0] - 2026-12-23

### Added

- `rgdesc-metatensor` with the feature `featomic-oracle` compares the SOAP power spectrum with `featomic` 0.6.0. `power_spectrum_parity` compares the values, `power_spectrum_gradient_parity` the derivatives with respect to the positions. Molecules, crystals, slabs and wires with up to 8 radial functions agree within 7.0e-12 (values) and 3.6e-11 (derivatives) of the largest entry of an atom. The reference page lists the settings, the measured differences and the constants between the two libraries.

### Changed

- **Breaking:** `OracleParityReport` of `rgdesc-metatensor` is `#[non_exhaustive]` and has the new fields `centers`, `max_rel_diff` and `worst`, the labels of the entry with the largest relative difference. No function of 0.3.1 returned this type.
- **Breaking:** the `readcon` feature works on `ConFrame` of `readcon-core` 0.27.2 (before: 0.17.1). `system_from_con_frame`, `eval_con_frame` and `eval_con_frame_with_jacobian` take this type, so a caller moves to `readcon-core` 0.27 with it. Coordinates come from `ConFrame::positions`, and a frame that does not hold one row of three numbers per atom record is refused with `DescError::InvalidGeometry`. Files of CON specification 4 are read as well; files that 0.3.1 could read give the same bits.
- `linkcell` moves from 0.4.2 to 0.8.7 and `minimage` from 0.2.3 to 0.3.5. Both are now caret requirements and are taken without their C interface, so a program that links `rgdesc` gets one copy of each and `librgdesc` exports only `rgdesc_*` symbols. Neighbour lists, minimum images, descriptor values and Jacobians keep every bit, except for the cells named under Fixed.
- `rgsafemath-core` moves from 0.10.1 to 0.11.0. Neighbour lists, descriptor values, Jacobians, pullback metrics and curvatures keep every bit.

### Fixed

- A periodic diagonal cell with a negative edge, such as `diag(7.3, -8.1, 9.7)`, lists all its neighbours, and `NeighborPair::shift` counts the vectors of the caller. In 0.3.1 such a cell lost pairs: 24 atoms had 58 of 74 directed pairs within 2.5 and 594 of 1094 within 6.5. SOAP, ACE, Steinhardt and chiral descriptors of these cells change. Cells with positive edges and sheared cells were not affected.
- `rgdesc-metatensor` compiles with the feature `metatensor-export`. `to_tensor_map` was written against another release of `metatensor` than the pinned 0.2.3, so no build with the feature succeeded. A size that overflows, or that does not fit into the 32-bit labels of `metatensor`, is now an error.

## [0.3.1] - 2026-12-22

### Changed

- `rgsafemath-core` moves from 0.6.0 to 0.10.1. Its compensated sums and dot products now run in SIMD kernels, so descriptor values, Jacobians and curvatures can differ from 0.3.0 in the last bits.

### Fixed

- `PullbackMetric::sectional_curvature` returns `DescError::InvalidGeometry` for collinear tangent vectors on every metric. The threshold on their angle was a fixed `2u`; it now follows the rounding of the inputs and the anisotropy of the metric. In 0.3.0 a pair such as `u` and `2.5 u` could pass as a plane, and the curvature returned for it was rounding noise (`2e14` at a damping of `0.25`, `-4e17` at `1e-6`).

## [0.3.0] - 2026-12-20

### Added

- The C ABI exports `rgdesc_oas_sample_count(active_rows, n_atoms, n_frozen, periodic)`, the OAS sample count used by `PullbackMetric`. ABI minor is 1.

### Changed

- **Breaking:** `PullbackMetric::from_jacobian_with_basis` takes `n_atoms`, `n_frozen`, and `periodic` after `precision`, so the OAS sample count can follow the cell. Callers of the 0.2.0 seven-argument form add the three arguments.
- `rgconf` moves from 0.3.0 to 0.6.0.
- Align workspace, C/C++, Fortran, Python, Meson, CMake, Pixi, citation, OpenGraph, and documentation metadata for release `0.3.0`.

### Fixed

- OAS shrinkage of a descriptor pullback takes its sample count from `oas_sample_count`: `min(active rows, N(N-1)/2 - F(F-1)/2)` in a free cell, where `F` is the number of frozen atoms, and the active-row count in a periodic cell. A free cell with fewer than two atoms uses `max(active rows, 1)`. A pair descriptor is unchanged. `PullbackMetric::from_descriptor` and `from_descriptor_with_basis` take `F` from the system; `from_jacobian_with_basis` takes it as an argument. `from_jacobian` and `regularized_pullback` have no cell and keep the row count.

## [0.2.0] - 2026-12-18

### Added

- Exact matrix-free analytic second-order derivatives (`directional_second_derivative` and `weighted_hessian_vec`, plus `supports_second_order` and allocating convenience helpers on `Descriptor`) across SOAP, ACE, Morse pair, inverse distance, `PairAngularChiral`, and Steinhardt ($q_l$ and Lechner-Dellago $\bar{q}_l$) descriptors via nonsingular solid-harmonic dual 1-jets (`real_spherical_harmonics_and_grad_jet`) and exact radial/cutoff second derivatives.
- Exact isometric-graph Levi-Civita Riemannian pullback geometry (`PullbackMetric`) over any second-order differentiable `Descriptor`:
  - Parameter-free Oracle Approximating Shrinkage (OAS) regularization (`damping == 0.0`, `oas_rho`) over constrained horizontal subspaces, plus caller-supplied orthonormal horizontal basis and unit-trace shrunk metric constructors (`from_jacobian_with_basis`, `from_descriptor_with_basis`) preserving the exact isometric graph immersion.
  - Optional ecosystem bridges in `rgdesc-core`: `--features eindir` (`PullbackObjective`, `PullbackEvaluation`, `PullbackStepResult`, `curvature_adaptive_descent_step`, `curvature_adaptive_step_along`) and `--features readcon` (`OwnedSystem`, `system_from_con_frame`, `eval_con_frame`, `eval_con_frame_with_jacobian`).
  - Exact Levi-Civita Christoffel symbol contraction (`levi_civita_christoffel` / `christoffel_from_d2`).
  - $O(\|v\|^3)$ second-order geodesic retraction (`geodesic_retraction`, `GeodesicRetractionResult`) and single-pass curvature-adaptive geodesic trust-region retraction (`curvature_adaptive_geodesic_retraction`, `CurvatureAdaptiveRetraction`).
  - First-order Levi-Civita parallel transport (`parallel_transport`).
  - Matrix-free Riemannian gradient (`riemannian_gradient`), Riemannian Hessian-vector product (`riemannian_hvp`), and Steihaug-Toint Riemannian truncated-Newton-CG solver (`riemannian_newton_cg`, `RiemannianNewtonCgResult`).
  - Exact Gauss second fundamental form (`SecondFundamentalForm`) and intrinsic normal, sectional, Ricci, mean, and scalar curvatures (`normal_curvature`, `sectional_curvature`, `ricci_curvature`, `scalar_curvature`).
- Full 5-language polyglot parity for exact second-order derivatives and `PullbackMetric`:
  - Rust (`rgdesc-core`).
  - C11 (`include/rgdesc.h`, `rgdesc-capi`: `rgdesc_supports_second_order`, `rgdesc_directional_second_derivative`, `rgdesc_weighted_hessian_vec`, and the `rgdesc_pullback_metric_*` API).
  - C++20 (`include/rgdesc.hpp`: RAII `PullbackMetric` class and second-order `Plan` methods).
  - Fortran 2008 (`fortran/src/rgdesc_ffi.f90`, `fortran/src/rgdesc.f90`: `rgdesc_pullback_metric` OOP wrapper and second-order `rgdesc_plan` methods).
  - Python (`crates/rgdesc-python`, `python/rgdesc/__init__.py`: PyO3/NumPy/DLPack `PullbackMetric` / `PyPullbackMetric`, `certified_weighted_gram`, and second-order `Plan` methods).
- Explicit `RGDESC_VERSION_MAJOR`, `RGDESC_VERSION_MINOR`, and `RGDESC_VERSION_PATCH` constants in `include/rgdesc_version.h`.
- Website and Diataxis documentation updates for `https://rgdesc.rgoswami.me`, including SEO/JSON-LD parity, refreshed logo and OpenGraph assets (`branding/logo/`, `docs/source/_static/`), and a dedicated Riemannian pullback geometry tutorial (`docs/orgmode/tutorials/riemannian_pullback_geometry.org`).

### Changed

- Zero-magic-number `rgsafemath-core` 0.6.0 numerical hygiene across descriptors, neighbor lists, spherical harmonics, pullback analysis, and Riemannian geometry: machine-derived tolerances via `unit_roundoff()`, 106-bit compensated `Sum2`/`dot2` reductions, overflow-safe `blue_norm2` norms, DGKS nullspace reorthogonalization via `mgs2_reorthogonalize`, two-sided Ruiz equilibration via `ruiz_equilibrate`, optional certified Ozaki Scheme II modular CRT Gram products via `ozaki2_gemm` (`GramPrecision::Certified`, `certified_weighted_gram`), and Kahan `angle_rad` 2-plane angles.
- Align package metadata and `https://rgdesc.rgoswami.me` homepage URLs across Cargo, Python (`pyproject.toml`), Pixi, CMake, Meson, Fortran (`fpm.toml`, `fortran/meson.build`), `CITATION.cff`, `codemeta.json`, and `include/rgdesc_version.h` for release `0.2.0`.

### Fixed

- Build hygiene: `scripts/meson_cargo_build.py` no longer passes `--locked` on untracked or stale git-ignored `Cargo.lock` files during Meson and wrap-git builds, enforcing `--locked` only when explicitly requested via `RGDESC_CARGO_LOCKED=1`, when `Cargo.lock` is git-tracked, or when building from a non-git sdist/tarball.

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
