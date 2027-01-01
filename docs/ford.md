---
project: rgdesc (Fortran bindings)
summary: Idiomatic Fortran 2008+ wrapper and iso_c_binding Foreign Function Interface (FFI) layer over the rgdesc C ABI, including exact 2nd-order AD and Levi-Civita Riemannian pullback geometry.
project_github: https://github.com/OmniPotentRPC/rgdesc
project_website: https://rgdesc.rgoswami.me
author: Rohit Goswami
email: rgoswami@ieee.org
license: mit
version: 0.6.0
src_dir: ../fortran/src
include: ../include
output_dir: _build/ford
css: ford.css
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

# Fortran API for `rgdesc`

The Fortran bindings for `rgdesc` provide two cleanly layered modules under `fortran/src/`:

1. **`rgdesc_ffi` (`fortran/src/rgdesc_ffi.f90`)**: Low-level `iso_c_binding` declarations
   matching `include/rgdesc.h`, covering versioned configuration structs, status codes,
   opaque handle pointers, first- and second-order AD entry points
   (`rgdesc_eval_jacobian`, `rgdesc_directional_second_derivative`,
   `rgdesc_weighted_hessian_vec`), and `rgdesc_pullback_metric_*` Levi-Civita Riemannian
   geometry bindings.
2. **`rgdesc` (`fortran/src/rgdesc.f90`)**: Fortran 2008 types with `final` cleanup and
   assumed-shape arrays: `rgdesc_system` (atoms with species, cell and frozen atoms),
   `rgdesc_plan` (features, dense and sparse first derivatives, exact second derivatives),
   `rgdesc_sparse_environments` and `rgdesc_pullback_metric` (geodesic retractions, parallel
   transport, Gauss curvatures). Coordinates have the shape `(3, n_atoms)` and all indices
   start at 1.

## Building with `fpm` or `Meson`

Both `fpm` and Meson builds link against `librgdesc` installed via `cargo-cinstall`
(`pkg-config --libs rgdesc`). See the
[C, C++20, and Fortran Getting Started tutorial](https://rgdesc.rgoswami.me/tutorials/getting_started_c_cpp_fortran.html)
for complete working examples.
