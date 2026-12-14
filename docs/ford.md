---
project: rgdesc (Fortran bindings)
summary: Idiomatic Fortran 2008+ wrapper and iso_c_binding FFI layer over the rgdesc C ABI v1.0.
project_github: https://github.com/OmniPotentRPC/rgdesc
project_website: https://rgdesc.rgoswami.me
author: Rohit Goswami
author_email: rgoswami@ieee.org
license: mit
version: 0.1.0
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
   matching `include/rgdesc.h` (ABI v1.0) — versioned configuration structs, status codes,
   opaque handle pointers, and direct C entry points (`rgdesc_soap_create`,
   `rgdesc_eval`, `rgdesc_eval_with_jacobian`, `rgdesc_regularized_pullback`, etc.).
2. **`rgdesc` (`fortran/src/rgdesc.f90`)**: High-level, memory-safe Fortran wrapper types
   with `final` destructors, assumed-shape `real(real64)` array interfaces, column-major to
   row-major transposition helpers for positions and dense Jacobians, and status-to-error
   diagnostics.

## Building with `fpm` or Meson

Both `fpm` and Meson builds link against `librgdesc` installed via `cargo-cinstall`
(`pkg-config --libs rgdesc`). See the
[C, C++20, and Fortran Getting Started tutorial](https://rgdesc.rgoswami.me/tutorials/getting_started_c_cpp_fortran.html)
for complete working examples.
