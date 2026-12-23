---
project: rgdesc (Fortran bindings)
summary: Idiomatic Fortran 2008+ wrapper and iso_c_binding FFI layer over the rgdesc C ABI v1.0, including exact 2nd-order AD and Levi-Civita Riemannian pullback geometry.
project_github: https://github.com/OmniPotentRPC/rgdesc
project_website: https://rgdesc.rgoswami.me
author: Rohit Goswami
email: rgoswami@ieee.org
license: mit
version: 0.4.0
src_dir: ../fortran/src
include: ../include
output_dir: _build/ford
display: public
         protected
source: true
graph: false
search: true
coloured_edges: true
sort: permission-alpha
extra_mods: iso_c_binding: https://gcc.gnu.org/onlinedocs/gfortran/ISO_005fC_005fBINDING.html
            iso_fortran_env: https://gcc.gnu.org/onlinedocs/gfortran/ISO_005fFORTRAN_005fENV.html
md_extensions: markdown.extensions.toc
               markdown.extensions.smarty
---

# rgdesc Fortran API

The Fortran bindings for `rgdesc` provide two cleanly layered modules under `fortran/src/`:

1. **`rgdesc_ffi` (`fortran/src/rgdesc_ffi.f90`)**: Low-level `iso_c_binding` declarations
   matching `include/rgdesc.h` (ABI v1.0) -- versioned configuration structs, status codes,
   opaque handle pointers, first- and second-order AD entry points
   (`rgdesc_eval_jacobian`, `rgdesc_directional_second_derivative`,
   `rgdesc_weighted_hessian_vec`), and `rgdesc_pullback_metric_*` Levi-Civita Riemannian
   geometry bindings.
2. **`rgdesc` (`fortran/src/rgdesc.f90`)**: High-level, memory-safe Fortran 2008 wrapper types
   (`rgdesc_plan`, `rgdesc_pullback_metric`) with `final` destructors, assumed-shape
   `real(real64)` array interfaces, zero-copy `(3, n_atoms)` coordinate handling, exact
   2nd-order AD, geodesic retractions, Gauss curvatures, and status-to-error diagnostics.

## Building with `fpm` or Meson

Both `fpm` and Meson builds link against `librgdesc` installed via `cargo-cinstall`
(`pkg-config --libs rgdesc`). See the
[C, C++20, and Fortran Getting Started tutorial](https://rgdesc.rgoswami.me/tutorials/getting_started_c_cpp_fortran.html)
for complete working examples.
