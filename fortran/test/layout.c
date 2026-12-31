/*
 * The structs of rgdesc.h for test_layout.f90, which reads them through the types of rgdesc_ffi.
 *
 * `numbered_TYPE` gives the values of a struct the numbers 1, 2, 3, ... in the order of the
 * header, and `default_TYPE` its default values. The initializers name no fields, so that
 * -Wextra reports a field of the header that has no number here.
 */
#include <stdint.h>

#include "rgdesc.h"

#define ADDRESS(type, number) ((const type *)(uintptr_t)(number))
#define MUTABLE(type, number) ((type *)(uintptr_t)(number))

/* `extent` receives the size of the struct in bytes and the number of its values. */
#define NUMBERED(type, count, ...)                  \
  void numbered_##type(type *x, size_t extent[2]) { \
    const type numbers = {__VA_ARGS__};             \
    *x = numbers;                                   \
    extent[0] = sizeof numbers;                     \
    extent[1] = (count);                            \
  }

NUMBERED(rgdesc_version_t, 2, 1, 2)

NUMBERED(rgdesc_system_t, 20, {1, 2}, 3, 4, ADDRESS(double, 5), ADDRESS(uint32_t, 6),
         ADDRESS(uint8_t, 7), (rgdesc_cell_kind_t)8, {9, 10, 11, 12, 13, 14, 15, 16, 17},
         {18, 19, 20})

NUMBERED(rgdesc_soap_config_t, 26, {1, 2}, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
         {14, 15, 16, 17, 18}, 19, 20, 21, 22, 23, 24, ADDRESS(uint32_t, 25), 26)

NUMBERED(rgdesc_ace_config_t, 14, {1, 2}, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
         ADDRESS(uint32_t, 13), 14)

NUMBERED(rgdesc_pair_config_t, 15, {1, 2}, 3, 4, 5, 6, 7, 8, {9, 10, 11, 12, 13, 14, 15})

NUMBERED(rgdesc_pair_angular_chiral_config_t, 12, {1, 2}, 3, 4, 5, 6, 7, 8, 9, {10, 11, 12})

NUMBERED(rgdesc_steinhardt_config_t, 15, {1, 2}, 3, 4, 5, 6, 7, 8, 9, 10, {11, 12, 13},
         ADDRESS(uint32_t, 14), 15)

NUMBERED(rgdesc_pullback_config_t, 6, {1, 2}, 3, 4, 5, 6)

NUMBERED(rgdesc_sparse_t, 12, {1, 2}, 3, 4, 5, 6, ADDRESS(double, 7), ADDRESS(size_t, 8),
         ADDRESS(uint32_t, 9), ADDRESS(size_t, 10), ADDRESS(size_t, 11), ADDRESS(double, 12))

NUMBERED(rgdesc_cna_t, 11, {1, 2}, 3, 4, 5, ADDRESS(uint32_t, 6), ADDRESS(double, 7),
         ADDRESS(size_t, 8), ADDRESS(size_t, 9), ADDRESS(int32_t, 10), ADDRESS(uint8_t, 11))

NUMBERED(rgdesc_align_cloud_t, 16, {1, 2}, 3, 4, ADDRESS(double, 5), ADDRESS(uint32_t, 6),
         ADDRESS(double, 7), ADDRESS(double, 8), {9, 10, 11}, {12, 13, 14, 15, 16})

NUMBERED(rgdesc_align_fit_config_t, 22, {1, 2}, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
         {17, 18, 19}, {20, 21, 22})

NUMBERED(rgdesc_align_fit_t, 38, {1, 2}, 3, {4, 5, 6, 7, 8, 9, 10, 11, 12}, {13, 14, 15, 16}, 17,
         {18, 19, 20}, {21, 22, 23}, {24, 25, 26}, 27, {28, 29, 30}, 31, 32, {33, 34, 35, 36, 37, 38})

NUMBERED(rgdesc_align_assign_config_t, 8, {1, 2}, 3, 4, 5, 6, 7, 8)

NUMBERED(rgdesc_align_assign_out_t, 9, {1, 2}, 3, MUTABLE(size_t, 4), MUTABLE(size_t, 5),
         MUTABLE(double, 6), 7, 8, 9)

NUMBERED(rgdesc_align_match_config_t, 42, {1, 2}, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
         ADDRESS(size_t, 17), 18, ADDRESS(size_t, 19), 20,
         {{21, 22}, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, {37, 38, 39},
          {40, 41, 42}})

NUMBERED(rgdesc_align_match_out_t, 50, {1, 2}, 3,
         {{4, 5},
          6,
          {7, 8, 9, 10, 11, 12, 13, 14, 15},
          {16, 17, 18, 19},
          20,
          {21, 22, 23},
          {24, 25, 26},
          {27, 28, 29},
          30,
          {31, 32, 33},
          34,
          35,
          {36, 37, 38, 39, 40, 41}},
         MUTABLE(size_t, 42), MUTABLE(size_t, 43), MUTABLE(double, 44), 45, 46, 47, 48, 49, 50)

#define DEFAULTS(type, value) \
  void default_##type(type *x) { *x = (value); }

DEFAULTS(rgdesc_version_t, ((rgdesc_version_t)RGDESC_VERSION_INIT))
DEFAULTS(rgdesc_system_t, rgdesc_system_default())
DEFAULTS(rgdesc_soap_config_t, rgdesc_soap_config_default())
DEFAULTS(rgdesc_ace_config_t, rgdesc_ace_config_default())
DEFAULTS(rgdesc_pair_config_t, rgdesc_pair_config_default())
DEFAULTS(rgdesc_pair_angular_chiral_config_t, rgdesc_pair_angular_chiral_config_default())
DEFAULTS(rgdesc_steinhardt_config_t, rgdesc_steinhardt_config_default())
DEFAULTS(rgdesc_pullback_config_t, rgdesc_pullback_config_default())
DEFAULTS(rgdesc_align_fit_config_t, rgdesc_align_fit_config_default())
DEFAULTS(rgdesc_align_match_config_t, rgdesc_align_match_config_default())
