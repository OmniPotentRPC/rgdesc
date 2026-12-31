/**
 * @file rgdesc.h
 * @brief Stable C99/C11 ABI for `rgdesc` differentiable atomistic structural descriptors.
 *
 * Layout discipline follows DLPack and `rgsaddle.h`: every wire struct opens
 * with an `rgdesc_version_t` and a 64-bit `flags` word, readers reject unknown
 * major versions with `RGDESC_ERR_ABI_MISMATCH`, and all cross-boundary integer
 * fields use fixed-width types (`stdint.h`).
 *
 * All functions are panic-safe across the FFI boundary. On any non-zero status,
 * `rgdesc_last_error()` returns a thread-local NUL-terminated diagnostic string
 * valid until the next `rgdesc_*` call on the calling thread.
 */
#ifndef RGDESC_H
#define RGDESC_H

#include <stddef.h>
#include <stdint.h>

#include "rgdesc_version.h"
#include "dlpack/dlpack.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Version header carried by every wire struct. */
typedef struct rgdesc_version_t {
  uint32_t major;
  uint32_t minor;
} rgdesc_version_t;

/** Initializer for the current ABI version header. */
#define RGDESC_VERSION_INIT { RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR }

/** Status codes returned by `rgdesc` C ABI entry points. */
typedef enum rgdesc_status_t {
  /** Operation succeeded. */
  RGDESC_OK = 0,
  /** Required pointer argument was NULL. */
  RGDESC_ERR_NULL = -1,
  /** Invalid descriptor configuration, flag, or text specification. */
  RGDESC_ERR_INVALID_CONFIG = -2,
  /** Invalid atomic coordinates, species, or simulation cell geometry. */
  RGDESC_ERR_INVALID_GEOMETRY = -3,
  /** Caller-provided buffer length did not match descriptor or DOF dimensions. */
  RGDESC_ERR_DIM_MISMATCH = -4,
  /** Wire struct major ABI version does not match `RGDESC_ABI_MAJOR`. */
  RGDESC_ERR_ABI_MISMATCH = -5,
  /** Linear algebra or pullback solver failure. */
  RGDESC_ERR_SOLVER = -6,
  /** Internal Rust panic caught at the FFI boundary. */
  RGDESC_ERR_PANIC = -7
} rgdesc_status_t;

/** Simulation cell boundary condition kind. */
typedef enum rgdesc_cell_kind_t {
  /** Non-periodic open cluster in free space. */
  RGDESC_CELL_FREE = 0,
  /** Orthorhombic box with side lengths along the diagonal of `cell`. */
  RGDESC_CELL_ORTHO = 1,
  /** General triclinic cell with row lattice vectors `[a; b; c]` in `cell`. */
  RGDESC_CELL_TRICLINIC = 2
} rgdesc_cell_kind_t;

/** Smooth cutoff switching function kind. */
typedef enum rgdesc_smoothing_t {
  /** Shifted cosine switching over `[cutoff - width, cutoff]`. */
  RGDESC_SMOOTHING_SHIFTED_COSINE = 0,
  /** C2 quintic polynomial switching over `[cutoff - width, cutoff]`. */
  RGDESC_SMOOTHING_POLYNOMIAL_C2 = 1,
  /** Hard step cutoff (no smooth envelope). */
  RGDESC_SMOOTHING_NONE = 2
} rgdesc_smoothing_t;

/** Radial basis family for spherical expansions (SOAP / ACE). */
typedef enum rgdesc_radial_basis_t {
  /** Orthonormalized Gaussian-Type Orbitals. */
  RGDESC_RADIAL_GTO = 0,
  /** Shifted Chebyshev polynomials of the first kind on `[0, cutoff]`. */
  RGDESC_RADIAL_CHEBYSHEV = 1,
  /** Normalized spherical Bessel basis. */
  RGDESC_RADIAL_SPHERICAL_BESSEL = 2
} rgdesc_radial_basis_t;

/** Aggregation mode mapping per-atom features to the output vector. */
typedef enum rgdesc_aggregation_t {
  /** Concatenated per-atom features `[n_atoms * d_atom]`. */
  RGDESC_AGG_PER_ATOM = 0,
  /** Mean across all atoms `[d_atom]`. */
  RGDESC_AGG_SYSTEM_MEAN = 1,
  /** Sum across all atoms `[d_atom]`. */
  RGDESC_AGG_SYSTEM_SUM = 2,
  /** Mean within each species channel `[n_species * d_atom]`. */
  RGDESC_AGG_SPECIES_MEAN = 3,
  /** Per-atom residual relative to its species mean `[n_atoms * d_atom]`. */
  RGDESC_AGG_SPECIES_LEFTOVER = 4
} rgdesc_aggregation_t;

/** Normalization applied to descriptor vectors. */
typedef enum rgdesc_normalization_t {
  /** No normalization. */
  RGDESC_NORM_NONE = 0,
  /** Unit Euclidean norm `x / ||x||_2`. */
  RGDESC_NORM_L2_UNIT = 1,
  /** Smooth contractive norm `x / sqrt(1 + ||x||_2^2)`. */
  RGDESC_NORM_CONTRACTIVE_L2 = 2
} rgdesc_normalization_t;

/** Structural class of an atom. */
typedef enum rgdesc_structure_class_t {
  /** Face-centred cubic. */
  RGDESC_STRUCTURE_FCC = 0,
  /** Hexagonal close packed. */
  RGDESC_STRUCTURE_HCP = 1,
  /** Body-centred cubic. */
  RGDESC_STRUCTURE_BCC = 2,
  /** Centre of an icosahedron. */
  RGDESC_STRUCTURE_ICOSAHEDRAL = 3,
  /** Simple cubic, a class of the template matching only. */
  RGDESC_STRUCTURE_SIMPLE_CUBIC = 4,
  /** None of these. */
  RGDESC_STRUCTURE_OTHER = 5
} rgdesc_structure_class_t;

/**
 * Borrowed view of an atomistic configuration.
 *
 * Positions are stored as `3 * n_atoms` contiguous Cartesian coordinates
 * `[x0, y0, z0, x1, y1, z1, ...]`.
 *
 * For `RGDESC_CELL_ORTHO`, box lengths are taken from the 3x3 diagonal
 * `(cell[0], cell[4], cell[8])` (if `cell[4] == 0 && cell[8] == 0` with
 * positive `cell[1], cell[2]`, falls back to `(cell[0], cell[1], cell[2])`).
 * For `RGDESC_CELL_TRICLINIC`, `cell` holds the 3x3 row-major lattice matrix
 * `[a_x, a_y, a_z, b_x, b_y, b_z, c_x, c_y, c_z]`.
 */
typedef struct rgdesc_system_t {
  /** Wire ABI version header (must have `major == RGDESC_ABI_MAJOR`). */
  rgdesc_version_t version;
  /** Reserved bitmask flags (must be 0). */
  uint64_t flags;
  /** Number of atoms in the configuration. */
  size_t n_atoms;
  /** Contiguous array of `3 * n_atoms` Cartesian coordinates. */
  const double *positions;
  /** Optional array of `n_atoms` atomic numbers (`NULL` for species-agnostic). */
  const uint32_t *atomic_numbers;
  /** Optional array of `n_atoms` mobile-atom flags (`0` = frozen, non-zero = mobile; `NULL` = all mobile). */
  const uint8_t *moving_mask;
  /** Periodic boundary condition kind. */
  rgdesc_cell_kind_t cell_kind;
  /** Row-major 3x3 simulation cell matrix. */
  double cell[9];
  /** Per-axis periodicity flags (`0` = open, non-zero = periodic). */
  uint8_t periodic[3];
} rgdesc_system_t;

/** Configuration for SOAP (\f$\nu = 2\f$) power-spectrum descriptors. */
typedef struct rgdesc_soap_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  double cutoff;
  uint32_t smoothing_kind;
  uint32_t radial_basis;
  double smoothing_width;
  double gaussian_width;
  uint32_t max_radial;
  uint32_t max_angular;
  uint8_t include_l0;
  uint8_t off_diagonal_sqrt2;
  uint8_t auto_scale_enabled;
  uint8_t _pad0[5];
  double center_atom_weight;
  double auto_cutoff_factor;
  double auto_gaussian_factor;
  double auto_smoothing_factor;
  uint32_t aggregation;
  uint32_t normalization;
  const uint32_t *species_vocab;
  size_t n_species;
} rgdesc_soap_config_t;

/** Configuration for ACE (\f$\nu = 3\f$) scalar bispectrum descriptors. */
typedef struct rgdesc_ace_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  double cutoff;
  uint32_t smoothing_kind;
  uint32_t radial_basis;
  double smoothing_width;
  double gaussian_width;
  uint32_t max_radial;
  uint32_t max_angular;
  uint32_t aggregation;
  uint32_t normalization;
  const uint32_t *species_vocab;
  size_t n_species;
} rgdesc_ace_config_t;

/** Configuration for inverse-distance and Morse pairwise coordinate descriptors. */
typedef struct rgdesc_pair_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  /** Regularization \f$\epsilon\f$ for inverse-distance \f$1 / \sqrt{r^2 + \epsilon}\f$. */
  double eps;
  /** Exponential decay parameter \f$\alpha\f$ for Morse pair coordinates. */
  double alpha;
  /** Short-range \f$1/r\f$ repulsion weight \f$\beta\f$ for Morse pair coordinates. */
  double beta;
  /** Reference equilibrium distance \f$r_e\f$ for Morse pair coordinates. */
  double r_eq;
  /** Non-zero to include moving-frozen pairs in inverse-distance descriptors. */
  uint8_t include_moving_frozen;
  uint8_t _pad0[7];
} rgdesc_pair_config_t;

/** Configuration for pair, angular and chiral features averaged over the atoms. */
typedef struct rgdesc_pair_angular_chiral_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  double cutoff;
  uint32_t smoothing_kind;
  /** Number of bins of the distance on `[0, cutoff]`, at least 1. */
  uint32_t n_radial_bins;
  double smoothing_width;
  /** Number of bins of the cosine of the angle between two neighbours, or 0. */
  uint32_t n_angular_bins;
  /** Non-zero to append the chiral moment, which changes its sign under a reflection. */
  uint8_t include_chiral;
  uint8_t _pad0[3];
} rgdesc_pair_angular_chiral_config_t;

/** Configuration for smooth Steinhardt bond-orientational order parameters. */
typedef struct rgdesc_steinhardt_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  double cutoff;
  uint32_t smoothing_kind;
  uint32_t aggregation;
  double smoothing_width;
  double norm_eps;
  uint32_t normalization;
  /** `0` for local \f$q_l\f$, non-zero for Lechner-Dellago averaged \f$\bar{q}_l\f$. */
  uint8_t averaged_qbar;
  uint8_t _pad0[3];
  /** Array of `n_l_values` angular momentum degrees \f$l\f$. */
  const uint32_t *l_values;
  size_t n_l_values;
} rgdesc_steinhardt_config_t;

/** Configuration for constrained weighted Tikhonov Jacobian pullback. */
typedef struct rgdesc_pullback_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  /** Positive Tikhonov damping parameter \f$\lambda\f$. */
  double damping;
  /** Maximum dimensionless step norm `||dx|| / length_scale`. */
  double trust_radius;
  /** Positive canonical length scale (e.g. `1.0`). */
  double length_scale;
} rgdesc_pullback_config_t;

/**
 * Features of every atom with their derivatives in sparse blocks.
 *
 * `rgdesc_eval_sparse` allocates the struct together with its arrays, and
 * `rgdesc_sparse_free` releases both. The arrays are contiguous and row-major. An array
 * without elements is `NULL`.
 *
 * The blocks of centre `c` are `support_offsets[c] <= b < support_offsets[c + 1]`, and
 * `blocks[(3 * b + xyz) * d_atom + f]` is the derivative of `features[c * d_atom + f]`
 * with respect to coordinate `xyz` of the moving atom `support[b]`. A derivative without
 * a block is zero.
 */
typedef struct rgdesc_sparse_t {
  /** ABI version of the library that filled the struct. */
  rgdesc_version_t version;
  /** Reserved bitmask flags (`0`). */
  uint64_t flags;
  /** Number of centres, one for each atom. */
  size_t n_centers;
  /** Number of features of one centre. */
  size_t d_atom;
  /** Number of blocks of all centres together. */
  size_t n_blocks;
  /** Features `[n_centers, d_atom]`. */
  const double *features;
  /** Index of the atom at each centre `[n_centers]`. */
  const size_t *center_indices;
  /** Atomic number of each centre `[n_centers]` (`0` for a system without species). */
  const uint32_t *center_species;
  /** First block of each centre, and `n_blocks` as the last entry `[n_centers + 1]`. */
  const size_t *support_offsets;
  /** Index of each block's atom among the moving atoms `[n_blocks]`, ascending in a centre. */
  const size_t *support;
  /** Derivatives `[n_blocks, 3, d_atom]`. */
  const double *blocks;
} rgdesc_sparse_t;

/**
 * Structural class of every atom from the bonds around it, and these bonds.
 *
 * `rgdesc_structure_cna` and `rgdesc_structure_adaptive_cna` allocate the struct together
 * with its arrays, and `rgdesc_cna_free` releases both. The arrays are contiguous and
 * row-major. An array without elements is `NULL`.
 *
 * The bonds of atom `i` are `offsets[i] <= b < offsets[i + 1]`, nearest first. Bond `b` goes to
 * the image of atom `neighbors[b]` that is displaced by `shifts[3 * b + k]` times lattice vector
 * `k`, for `k` from 0 to 2. With one cutoff for all atoms every bond is listed at both of its
 * atoms. With a cutoff for every atom the bonds go to its 12 or 14 nearest neighbours, and these
 * can have nearer ones and no bond to it.
 */
typedef struct rgdesc_cna_t {
  /** ABI version of the library that filled the struct. */
  rgdesc_version_t version;
  /** Reserved bitmask flags (`0`). */
  uint64_t flags;
  /** Number of atoms. */
  size_t n_atoms;
  /** Number of bonds of all atoms together. */
  size_t n_bonds;
  /** Class of each atom `[n_atoms]`, a value of `rgdesc_structure_class_t`. */
  const uint32_t *classes;
  /** Distance below which two atoms around each atom are bonded `[n_atoms]`. */
  const double *cutoffs;
  /** First bond of each atom, and `n_bonds` as the last entry `[n_atoms + 1]`. */
  const size_t *offsets;
  /** Atom at the other end of each bond `[n_bonds]`. */
  const size_t *neighbors;
  /** Lattice shift of the image at the other end of each bond `[n_bonds, 3]`. */
  const int32_t *shifts;
  /**
   * Signature of each bond `[n_bonds, 3]`: the common neighbours of its two atoms, the bonds
   * between these, and the bonds in the longest chain of them. The third number is 0 when the
   * second one is above 12. Numbers above 255 are given as 255.
   */
  const uint8_t *signatures;
} rgdesc_cna_t;

/** Opaque precomputed descriptor evaluation plan. */
typedef struct rgdesc_plan_t rgdesc_plan_t;

/** Opaque pre-factored constrained Riemannian pullback metric handle. */
typedef struct rgdesc_pullback_metric_t rgdesc_pullback_metric_t;

/** Return default-initialized SOAP configuration matching `rgdesc-core`. */
static inline rgdesc_soap_config_t rgdesc_soap_config_default(void) {
  rgdesc_soap_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.cutoff = 4.0;
  cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
  cfg.radial_basis = RGDESC_RADIAL_GTO;
  cfg.smoothing_width = 0.5;
  cfg.gaussian_width = 0.3;
  cfg.max_radial = 6u;
  cfg.max_angular = 4u;
  cfg.include_l0 = 1u;
  cfg.off_diagonal_sqrt2 = 1u;
  cfg.auto_scale_enabled = 0u;
  cfg._pad0[0] = 0u;
  cfg._pad0[1] = 0u;
  cfg._pad0[2] = 0u;
  cfg._pad0[3] = 0u;
  cfg._pad0[4] = 0u;
  cfg.center_atom_weight = 1.0;
  cfg.auto_cutoff_factor = 1.35;
  cfg.auto_gaussian_factor = 0.12;
  cfg.auto_smoothing_factor = 0.15;
  cfg.aggregation = RGDESC_AGG_SYSTEM_MEAN;
  cfg.normalization = RGDESC_NORM_NONE;
  cfg.species_vocab = NULL;
  cfg.n_species = 0u;
  return cfg;
}

/** Return default-initialized ACE configuration matching `rgdesc-core`. */
static inline rgdesc_ace_config_t rgdesc_ace_config_default(void) {
  rgdesc_ace_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.cutoff = 4.0;
  cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
  cfg.radial_basis = RGDESC_RADIAL_GTO;
  cfg.smoothing_width = 0.5;
  cfg.gaussian_width = 0.35;
  cfg.max_radial = 4u;
  cfg.max_angular = 4u;
  cfg.aggregation = RGDESC_AGG_SYSTEM_MEAN;
  cfg.normalization = RGDESC_NORM_NONE;
  cfg.species_vocab = NULL;
  cfg.n_species = 0u;
  return cfg;
}

/** Return default-initialized pair (inverse-distance / Morse) configuration. */
static inline rgdesc_pair_config_t rgdesc_pair_config_default(void) {
  rgdesc_pair_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.eps = 1e-18;
  cfg.alpha = 1.7;
  cfg.beta = 0.01;
  cfg.r_eq = 1.5;
  cfg.include_moving_frozen = 1u;
  cfg._pad0[0] = 0u;
  cfg._pad0[1] = 0u;
  cfg._pad0[2] = 0u;
  cfg._pad0[3] = 0u;
  cfg._pad0[4] = 0u;
  cfg._pad0[5] = 0u;
  cfg._pad0[6] = 0u;
  return cfg;
}

/** Return default-initialized pair, angular and chiral configuration matching `rgdesc-core`. */
static inline rgdesc_pair_angular_chiral_config_t
rgdesc_pair_angular_chiral_config_default(void) {
  rgdesc_pair_angular_chiral_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.cutoff = 4.5;
  cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
  cfg.n_radial_bins = 12u;
  cfg.smoothing_width = 0.5;
  cfg.n_angular_bins = 8u;
  cfg.include_chiral = 1u;
  cfg._pad0[0] = 0u;
  cfg._pad0[1] = 0u;
  cfg._pad0[2] = 0u;
  return cfg;
}

/** Return default-initialized Steinhardt configuration (`l_values` must be set by caller). */
static inline rgdesc_steinhardt_config_t rgdesc_steinhardt_config_default(void) {
  rgdesc_steinhardt_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.cutoff = 3.5;
  cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
  cfg.aggregation = RGDESC_AGG_PER_ATOM;
  cfg.smoothing_width = 0.4;
  cfg.norm_eps = 1e-16;
  cfg.normalization = RGDESC_NORM_NONE;
  cfg.averaged_qbar = 0u;
  cfg._pad0[0] = 0u;
  cfg._pad0[1] = 0u;
  cfg._pad0[2] = 0u;
  cfg.l_values = NULL;
  cfg.n_l_values = 0u;
  return cfg;
}

/** Return default-initialized pullback configuration matching `rgdesc-core`. */
static inline rgdesc_pullback_config_t rgdesc_pullback_config_default(void) {
  rgdesc_pullback_config_t cfg;
  cfg.version.major = RGDESC_ABI_MAJOR;
  cfg.version.minor = RGDESC_ABI_MINOR;
  cfg.flags = 0u;
  cfg.damping = 1e-2;
  cfg.trust_radius = 0.05;
  cfg.length_scale = 1.0;
  return cfg;
}

/** Return default-initialized free-space system view (caller sets `n_atoms` and `positions`). */
static inline rgdesc_system_t rgdesc_system_default(void) {
  rgdesc_system_t sys;
  size_t i;
  sys.version.major = RGDESC_ABI_MAJOR;
  sys.version.minor = RGDESC_ABI_MINOR;
  sys.flags = 0u;
  sys.n_atoms = 0u;
  sys.positions = NULL;
  sys.atomic_numbers = NULL;
  sys.moving_mask = NULL;
  sys.cell_kind = RGDESC_CELL_FREE;
  for (i = 0u; i < 9u; ++i) {
    sys.cell[i] = 0.0;
  }
  sys.periodic[0] = 0u;
  sys.periodic[1] = 0u;
  sys.periodic[2] = 0u;
  return sys;
}

/** Query the library's compiled ABI version. */
rgdesc_version_t rgdesc_abi_version(void);

/**
 * Return the thread-local error message from the last `rgdesc_*` call.
 *
 * Always returns a valid NUL-terminated UTF-8 string (empty after `RGDESC_OK`).
 * The pointer remains valid until the next `rgdesc_*` call on the same thread.
 */
const char *rgdesc_last_error(void);

/** Create a SOAP descriptor plan. */
rgdesc_status_t rgdesc_plan_create_soap(
    const rgdesc_soap_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Create an ACE (\f$\nu = 3\f$) descriptor plan. */
rgdesc_status_t rgdesc_plan_create_ace(
    const rgdesc_ace_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Create an inverse interatomic distance descriptor plan. */
rgdesc_status_t rgdesc_plan_create_invdist(
    const rgdesc_pair_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Create a Zhu-Thompson-Martinez Morse pair descriptor plan. */
rgdesc_status_t rgdesc_plan_create_morse(
    const rgdesc_pair_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Create a plan for pair, angular and chiral features averaged over the atoms. */
rgdesc_status_t rgdesc_plan_create_pair_angular_chiral(
    const rgdesc_pair_angular_chiral_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Create a smooth Steinhardt bond-orientational order parameter plan. */
rgdesc_status_t rgdesc_plan_create_steinhardt(
    const rgdesc_steinhardt_config_t *cfg,
    rgdesc_plan_t **out_plan);

/** Decode a framed binary Cap'n Proto `RgDescConfig` message (`descriptor.capnp` of `rgconf`). */
rgdesc_status_t rgdesc_plan_from_capnp(
    const uint8_t *capnp_bytes,
    size_t capnp_len,
    rgdesc_plan_t **out_plan);

/**
 * Encode a `rgdesc_soap_config_t` into a framed binary Cap'n Proto `RgDescConfig`.
 * Pass `out_bytes == NULL` to query the required byte length in `*out_len`.
 */
rgdesc_status_t rgdesc_soap_config_to_capnp(
    const rgdesc_soap_config_t *cfg,
    uint8_t *out_bytes,
    size_t out_cap,
    size_t *out_len);

/** Destroy a descriptor plan created by `rgdesc_plan_*` (`NULL` is a safe no-op). */
void rgdesc_plan_destroy(rgdesc_plan_t *plan);

/** Query the output descriptor vector length `D` for `sys`. */
rgdesc_status_t rgdesc_plan_dim(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    size_t *out_dim);

/** Write the 64-character lowercase SHA-256 hex digest (plus NUL) of the plan schema. */
rgdesc_status_t rgdesc_plan_digest_hex(
    const rgdesc_plan_t *plan,
    char out_hex[65]);

/** Evaluate the descriptor vector `out_desc[0..desc_len]` for `sys`. */
rgdesc_status_t rgdesc_eval(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    double *out_desc,
    size_t desc_len);

/**
 * Evaluate the descriptor vector and dense row-major Jacobian `[D, 3 * n_moving]`.
 *
 * `desc_len` must equal `D` and `jac_len` must equal `D * 3 * n_moving`.
 */
rgdesc_status_t rgdesc_eval_jacobian(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    double *out_desc,
    size_t desc_len,
    double *out_jac,
    size_t jac_len);

/**
 * Evaluate the features of every atom and their derivatives with respect to the moving
 * atoms within the cutoff.
 *
 * The features are those of a plan with `RGDESC_AGG_PER_ATOM` and the normalization of
 * `plan`, whichever aggregation `plan` has. SOAP plans implement it; every other plan
 * returns `RGDESC_ERR_INVALID_CONFIG`.
 *
 * The caller releases `*out_sparse` with `rgdesc_sparse_free`. After an error it is `NULL`.
 */
rgdesc_status_t rgdesc_eval_sparse(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    rgdesc_sparse_t **out_sparse);

/** Release the result of `rgdesc_eval_sparse` (`NULL` is a safe no-op). */
void rgdesc_sparse_free(rgdesc_sparse_t *sparse);

/** Evaluate the Jacobian-vector product `out_jvp = J * v_cart`. */
rgdesc_status_t rgdesc_jvp(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *v_cart,
    size_t v_len,
    double *out_jvp,
    size_t out_len);

/** Evaluate the vector-Jacobian product (adjoint pullback) `out_vjp = J^T * u_desc`. */
rgdesc_status_t rgdesc_vjp(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *u_desc,
    size_t u_len,
    double *out_vjp,
    size_t out_len);

/**
 * Solve the constrained weighted Tikhonov Jacobian pullback.
 *
 * @param jacobian           Row-major Jacobian matrix `[d, n_dof]`.
 * @param d                  Number of descriptor rows.
 * @param n_dof              Number of Cartesian degrees of freedom.
 * @param desired            Desired descriptor step `[d]`.
 * @param weights            Optional positive weights `[d]` (`NULL` defaults to all 1.0).
 * @param frozen_mask        Optional coordinate freeze flags `[n_dof]` (`NULL` = none frozen).
 * @param remove_translation Non-zero to project out global 3D translation modes.
 * @param cfg                Pullback solver parameters.
 * @param out_step           Output Cartesian step `[n_dof]`.
 * @param out_residual       Optional output realized weighted residual norm (may be `NULL`).
 * @param out_clipped        Optional output flag set to 1 if trust-radius clipping occurred (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback(
    const double *jacobian,
    size_t d,
    size_t n_dof,
    const double *desired,
    const double *weights,
    const uint8_t *frozen_mask,
    uint8_t remove_translation,
    const rgdesc_pullback_config_t *cfg,
    double *out_step,
    double *out_residual,
    uint8_t *out_clipped);

/**
 * Detect active/defective atoms via Wilson-Hilferty cube-root split-MAD outlier z-scores.
 *
 * If `per_atom_b` is `NULL`, runs single-configuration median-deviation detection on
 * `per_atom_a` (row-major `[n_atoms, d_atom]`). If `per_atom_b` is non-NULL, runs on
 * the endpoint difference `per_atom_a - per_atom_b`.
 *
 * @param per_atom_a Row-major per-atom descriptors `[n_atoms, d_atom]`.
 * @param per_atom_b Optional second configuration `[n_atoms, d_atom]` (`NULL` for single-frame).
 * @param n_atoms    Number of atoms.
 * @param d_atom     Descriptor dimension per atom.
 * @param k_sigma    Outlier z-score threshold.
 * @param out_mask   Output boolean mask `[n_atoms]` (`1` = active, `0` = spectator).
 * @param out_scores Optional output robust z-scores `[n_atoms]` (may be `NULL`).
 */
rgdesc_status_t rgdesc_active_atoms(
    const double *per_atom_a,
    const double *per_atom_b,
    size_t n_atoms,
    size_t d_atom,
    double k_sigma,
    uint8_t *out_mask,
    double *out_scores);

/**
 * Evaluate the descriptor vector and export it as an owning 1-D CPU float64 `DLManagedTensor`.
 *
 * The caller takes ownership of `*out_tensor` and must release it by calling
 * `(*out_tensor)->deleter(*out_tensor)` when finished.
 */
rgdesc_status_t rgdesc_eval_dlpack(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    struct DLManagedTensor **out_tensor);

/* ========================================================================= *
 * Exact Second-Order Differentiation & Levi-Civita Pullback Geometry        *
 * ========================================================================= */

/**
 * Return 1 if `plan` implements exact analytic second-order derivatives
 * (`rgdesc_directional_second_derivative` and `rgdesc_weighted_hessian_vec`),
 * or 0 otherwise (including if `plan == NULL`).
 */
int rgdesc_supports_second_order(const rgdesc_plan_t *plan);

/**
 * Evaluate the exact analytic second directional derivative
 * `out[mu] = D^2 p_mu(x)[u, v] = u^T (nabla_x^2 p_mu(x)) v`.
 *
 * @param plan    Descriptor plan handle.
 * @param sys     Atomic system configuration.
 * @param u       First Cartesian tangent vector `[n_dof]`.
 * @param v       Second Cartesian tangent vector `[n_dof]`.
 * @param n_dof   Number of moving Cartesian DOFs (`3 * n_moving`).
 * @param out     Output descriptor-space second derivative `[out_len]`.
 * @param out_len Expected descriptor dimension `D`.
 */
rgdesc_status_t rgdesc_directional_second_derivative(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *u,
    const double *v,
    size_t n_dof,
    double *out,
    size_t out_len);

/**
 * Evaluate the exact analytic weighted Hessian-vector product (adjoint second derivative)
 * `out = (D_v J(x))^T w = sum_{mu=1}^D w_mu (nabla_x^2 p_mu(x)) v`.
 *
 * @param plan    Descriptor plan handle.
 * @param sys     Atomic system configuration.
 * @param w       Descriptor-space weight vector `[w_len]`.
 * @param w_len   Descriptor dimension `D`.
 * @param v       Cartesian tangent vector `[n_dof]`.
 * @param n_dof   Number of moving Cartesian DOFs (`3 * n_moving`).
 * @param out     Output Cartesian weighted Hessian-vector product `[out_len]`.
 * @param out_len Expected DOF length (`3 * n_moving`).
 */
rgdesc_status_t rgdesc_weighted_hessian_vec(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *w,
    size_t w_len,
    const double *v,
    size_t n_dof,
    double *out,
    size_t out_len);

/**
 * Pre-factor the constrained Riemannian pullback metric
 * `G_lambda = J_Z^T W J_Z + lambda I_k` at configuration `sys`.
 *
 * @param plan               Descriptor plan handle.
 * @param sys                Atomic system configuration.
 * @param weights            Optional positive descriptor weights `[weights_len]` (`NULL` = uniform 1.0).
 * @param weights_len        Descriptor dimension `D` (or `0` when `weights == NULL`).
 * @param frozen_mask        Optional coordinate freeze flags `[n_dof]` (`NULL` = unconstrained).
 * @param n_dof              Number of moving Cartesian DOFs (`3 * n_moving`, or `0` when `frozen_mask == NULL`).
 * @param remove_translation Non-zero to project out global 3D translation modes.
 * @param damping            Tikhonov damping `>= 0.0` (`0.0` selects parameter-free closed-form OAS).
 * @param status_out         Optional output status code (may be `NULL`).
 * @return Owned metric handle on success, or `NULL` on failure (check `*status_out` / `rgdesc_last_error()`).
 */
rgdesc_pullback_metric_t *rgdesc_pullback_metric_create(
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *weights,
    size_t weights_len,
    const uint8_t *frozen_mask,
    size_t n_dof,
    uint8_t remove_translation,
    double damping,
    rgdesc_status_t *status_out);

/** Destroy a pullback metric handle created by `rgdesc_pullback_metric_create` (`NULL` is a safe no-op). */
void rgdesc_pullback_metric_free(rgdesc_pullback_metric_t *metric);

/** Return the effective Tikhonov damping `lambda > 0` (`0.0` if `metric == NULL`). */
double rgdesc_pullback_metric_eff_damping(const rgdesc_pullback_metric_t *metric);

/** Return the closed-form OAS shrinkage coefficient (`NaN` if explicit damping was used or `metric == NULL`). */
double rgdesc_pullback_metric_oas_rho(const rgdesc_pullback_metric_t *metric);

/**
 * Sample count for OAS shrinkage of a descriptor Jacobian.
 *
 * Owned by `rgdesc-core`: a free cell uses
 * `min(active_rows, N(N-1)/2 - F(F-1)/2)`, and a free cell with fewer than
 * two atoms uses `max(active_rows, 1)`. A periodic cell returns
 * `active_rows`. `n_frozen` is clamped to `n_atoms`.
 *
 * @param active_rows Active Jacobian rows.
 * @param n_atoms     Atom count, including frozen atoms.
 * @param n_frozen    Frozen-atom count.
 * @param periodic    Non-zero when the cell is periodic.
 */
size_t rgdesc_oas_sample_count(size_t active_rows, size_t n_atoms,
                               size_t n_frozen, uint8_t periodic);

/** Return the unregularized weighted Gram trace `tr(J_Z^T W J_Z)` (`0.0` if `metric == NULL`). */
double rgdesc_pullback_metric_trace_gram(const rgdesc_pullback_metric_t *metric);

/** Return the constrained horizontal subspace dimension `k = dim(H)` (`0` if `metric == NULL`). */
size_t rgdesc_pullback_metric_free_dim(const rgdesc_pullback_metric_t *metric);

/** Return the ambient moving Cartesian DOF count `n_dof = 3 * n_moving` (`0` if `metric == NULL`). */
size_t rgdesc_pullback_metric_n_dof(const rgdesc_pullback_metric_t *metric);

/** Compute the exact pullback metric inner product `<u_H, v_H>_{G_lambda}`. */
rgdesc_status_t rgdesc_pullback_metric_inner(
    const rgdesc_pullback_metric_t *metric,
    const double *u,
    const double *v,
    size_t n_dof,
    double *inner_out);

/** Compute the overflow-safe pullback metric norm `||v_H||_{G_lambda}`. */
rgdesc_status_t rgdesc_pullback_metric_norm(
    const rgdesc_pullback_metric_t *metric,
    const double *v,
    size_t n_dof,
    double *norm_out);

/** Compute the constrained Riemannian gradient `g_R = Z G_lambda^{-1} Z^T euc_grad`. */
rgdesc_status_t rgdesc_pullback_metric_riemannian_gradient(
    const rgdesc_pullback_metric_t *metric,
    const double *euc_grad,
    size_t n_dof,
    double *rgrad_out);

/**
 * Compute the exact Levi-Civita Christoffel contraction `gamma_out = Gamma(x)[u_H, v_H]`.
 */
rgdesc_status_t rgdesc_pullback_metric_christoffel(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *u,
    const double *v,
    size_t n_dof,
    double *gamma_out);

/**
 * Compute the exact second-order geodesic retraction displacement
 * `step_out = v_H - 0.5 * Gamma(x)[v_H, v_H]`.
 *
 * @param metric           Pre-factored pullback metric handle.
 * @param plan             Descriptor plan handle matching `metric`.
 * @param sys              Atomic system view at configuration `x`.
 * @param v                Input Cartesian tangent velocity `[n_dof]`.
 * @param n_dof            Number of moving Cartesian DOFs.
 * @param step_out         Output Cartesian displacement `[n_dof]`.
 * @param kappa_normal_out Optional output normal curvature `||II(v, v)||_2 / ||v_H||_G^2` (may be `NULL`).
 * @param accel_ratio_out  Optional output geodesic acceleration ratio `||Gamma[v, v]||_G / ||v_H||_G` (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_geodesic_retract(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *v,
    size_t n_dof,
    double *step_out,
    double *kappa_normal_out,
    double *accel_ratio_out);

/**
 * Compute exact first-order Levi-Civita parallel transport
 * `out = w_H - Gamma(x)[v_H, w_H]` of tangent vector `w` along step `v`.
 */
rgdesc_status_t rgdesc_pullback_metric_parallel_transport(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *v,
    const double *w,
    size_t n_dof,
    double *out);

/**
 * Compute the exact matrix-free Riemannian Hessian-vector product `Hess_{G_lambda} E(x)[v_H]`.
 *
 * @param metric   Pre-factored pullback metric handle.
 * @param plan     Descriptor plan handle matching `metric`.
 * @param sys      Atomic system view at configuration `x`.
 * @param euc_grad Euclidean gradient `nabla E(x)` `[n_dof]`.
 * @param euc_hvp  Euclidean Hessian-vector product `(nabla^2 E(x)) v_H` `[n_dof]`.
 * @param v        Tangent direction `[n_dof]`.
 * @param n_dof    Number of moving Cartesian DOFs.
 * @param rhvp_out Output Riemannian Hessian-vector product `[n_dof]`.
 */
rgdesc_status_t rgdesc_pullback_metric_riemannian_hvp(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *euc_grad,
    const double *euc_hvp,
    const double *v,
    size_t n_dof,
    double *rhvp_out);

/**
 * Compute parameter-free directional normal curvature diagnostics along `v`.
 *
 * All three output pointers are optional (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_normal_curvature(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *v,
    size_t n_dof,
    double *kappa_normal_out,
    double *curvature_radius_out,
    double *accel_ratio_out);

/**
 * Compute exact intrinsic Riemannian sectional curvature `K(u, v)` of `span(u_H, v_H)`
 * via the Gauss equation of the isometric graph immersion.
 *
 * @param metric      Pre-factored pullback metric handle.
 * @param plan        Descriptor plan handle matching `metric`.
 * @param sys         Atomic system view at configuration `x`.
 * @param u           First Cartesian tangent vector `[n_dof]`.
 * @param v           Second Cartesian tangent vector `[n_dof]`.
 * @param n_dof       Number of moving Cartesian DOFs.
 * @param k_out       Optional output sectional curvature `K(u, v)` (may be `NULL`).
 * @param riemann_out Optional output Riemann contraction `R(u, v, v, u)` (may be `NULL`).
 * @param area_sq_out Optional output squared parallelogram area `area_sq` (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_sectional_curvature(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *u,
    const double *v,
    size_t n_dof,
    double *k_out,
    double *riemann_out,
    double *area_sq_out);

/**
 * Compute parameter-free curvature-adaptive second-order geodesic trust-region retraction.
 *
 * Scales the horizontal tangent step by `t_eff = min(1, 1 / (kappa_N * ||v_H||_G), 2 / eta)`
 * and writes `step_out = t_eff * v_H - 0.5 * t_eff^2 * Gamma(x)[v_H, v_H]`.
 *
 * @param metric               Pre-factored pullback metric handle.
 * @param plan                 Descriptor plan handle matching `metric`.
 * @param sys                  Atomic system view at configuration `x`.
 * @param v                    Input Cartesian tangent velocity `[n_dof]`.
 * @param n_dof                Number of moving Cartesian DOFs.
 * @param step_out             Output Cartesian displacement `[n_dof]`.
 * @param step_scale_out       Optional output geometric step scale `t_eff` in `(0, 1]` (may be `NULL`).
 * @param clipped_out          Optional output flag (`1` if `t_eff < 1`, `0` otherwise; may be `NULL`).
 * @param kappa_normal_out     Optional output normal curvature `kappa_N` (may be `NULL`).
 * @param curvature_radius_out Optional output normal curvature radius `1 / kappa_N` (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_curvature_adaptive_retract(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *v,
    size_t n_dof,
    double *step_out,
    double *step_scale_out,
    uint8_t *clipped_out,
    double *kappa_normal_out,
    double *curvature_radius_out);

/**
 * Compute exact intrinsic directional Ricci curvature along `u_H` via the
 * contracted Gauss equation of the isometric graph immersion.
 *
 * All three output pointers are optional (may be `NULL`).
 *
 * @param metric                  Pre-factored pullback metric handle.
 * @param plan                    Descriptor plan handle matching `metric`.
 * @param sys                     Atomic system view at configuration `x`.
 * @param u                       Cartesian tangent direction `[n_dof]`.
 * @param n_dof                   Number of moving Cartesian DOFs.
 * @param ricci_uu_out            Optional output unnormalized `Ric(u_H, u_H)` (may be `NULL`).
 * @param normalized_ricci_out    Optional output `Ric(u_H, u_H) / ||u_H||_G^2` (may be `NULL`).
 * @param mean_curvature_norm_out Optional output mean curvature vector norm `||H||_2` (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_ricci_curvature(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    const double *u,
    size_t n_dof,
    double *ricci_uu_out,
    double *normalized_ricci_out,
    double *mean_curvature_norm_out);

/**
 * Compute exact intrinsic Riemannian scalar curvature `S(x)` via the Gauss
 * equation of the isometric graph immersion.
 *
 * All four output pointers are optional (may be `NULL`).
 *
 * @param metric                      Pre-factored pullback metric handle.
 * @param plan                        Descriptor plan handle matching `metric`.
 * @param sys                         Atomic system view at configuration `x`.
 * @param scalar_curvature_out        Optional output intrinsic scalar curvature `S(x)` (may be `NULL`).
 * @param mean_curvature_norm_out     Optional output mean curvature vector norm `||H||_2` (may be `NULL`).
 * @param frobenius_ii_sq_out         Optional output squared Frobenius norm `||II||_F^2` (may be `NULL`).
 * @param mean_sectional_curvature_out Optional output average sectional curvature `S(x) / (k * (k - 1))` (may be `NULL`).
 */
rgdesc_status_t rgdesc_pullback_metric_scalar_curvature(
    const rgdesc_pullback_metric_t *metric,
    const rgdesc_plan_t *plan,
    const rgdesc_system_t *sys,
    double *scalar_curvature_out,
    double *mean_curvature_norm_out,
    double *frobenius_ii_sq_out,
    double *mean_sectional_curvature_out);

/* ========================================================================= *
 * Structure of Crystals and Clusters                                        *
 * ========================================================================= */

/**
 * Classify every atom by the bonds around it, where two atoms closer than `cutoff` are bonded.
 *
 * For a close-packed crystal the cutoff belongs between the first and the second shell of
 * neighbours, for a body-centred one between the second and the third.
 *
 * The caller releases `*out_cna` with `rgdesc_cna_free`. After an error it is `NULL`.
 */
rgdesc_status_t rgdesc_structure_cna(
    const rgdesc_system_t *sys,
    double cutoff,
    rgdesc_cna_t **out_cna);

/**
 * Classify every atom by the bonds around it, with a cutoff from the distances of its 12 or 14
 * nearest neighbours.
 *
 * An atom with fewer than 12 neighbours has no bond, the cutoff 0 and the class
 * `RGDESC_STRUCTURE_OTHER`.
 *
 * The caller releases `*out_cna` with `rgdesc_cna_free`. After an error it is `NULL`.
 */
rgdesc_status_t rgdesc_structure_adaptive_cna(
    const rgdesc_system_t *sys,
    rgdesc_cna_t **out_cna);

/** Release the result of a common-neighbour analysis (`NULL` is a safe no-op). */
void rgdesc_cna_free(rgdesc_cna_t *cna);

/**
 * Compare the neighbours of every atom with ideal structures (polyhedral template matching).
 *
 * The cubic templates have the axes of the unit cell along the coordinates. The layers of the
 * hexagonal one are normal to `z`, with a neighbour along `x`.
 *
 * All four output pointers are optional (may be `NULL`).
 *
 * @param sys                   Atomic system.
 * @param rmsd_max              Largest deviation at which an atom gets the class of the closest
 *                              template, not negative. It can be infinite.
 * @param out_classes           Classes `[n_atoms]`, values of `rgdesc_structure_class_t`.
 * @param out_rmsd              Deviations `[n_atoms]`: the root of the mean squared distance
 *                              between the atoms and the points of the closest template, in
 *                              units of the mean distance of the neighbours in it. Infinite for
 *                              an atom that no template fits.
 * @param out_quaternions       Unit quaternions `[n_atoms, 4]` in the order `w, x, y, z` of the
 *                              rotations from the template to the atoms.
 * @param out_nearest_distances Distances of the nearest neighbours in the scaled template
 *                              `[n_atoms]`. NaN for an atom that no template fits.
 */
rgdesc_status_t rgdesc_structure_ptm(
    const rgdesc_system_t *sys,
    double rmsd_max,
    uint32_t *out_classes,
    double *out_rmsd,
    double *out_quaternions,
    double *out_nearest_distances);

/**
 * Count the rings of three, four and five bonded atoms in which no other two atoms are bonded.
 *
 * A periodic system returns `RGDESC_ERR_INVALID_CONFIG`. Both output pointers are optional (may
 * be `NULL`).
 *
 * @param sys        Atomic system without a periodic axis.
 * @param cutoff     Distance below which two atoms are bonded.
 * @param out_counts Numbers of triangles, squares and pentagons.
 * @param out_atoms  Numbers of triangles, squares and pentagons through each atom
 *                   `[n_atoms, 3]`.
 */
rgdesc_status_t rgdesc_structure_rings(
    const rgdesc_system_t *sys,
    double cutoff,
    size_t out_counts[3],
    uint32_t *out_atoms);


/**
 * Borrowed atoms for a rigid fit.
 *
 * `positions` holds `3 * n_atoms` coordinates `[x0, y0, z0, ...]`.
 * `species` and `masses` are optional and, when present, have `n_atoms` entries.
 * `cell` is an optional row-major lattice `[a_x, a_y, a_z, b_x, b_y, b_z, c_x, c_y, c_z]`.
 * An axis of `periodic` is periodic when its byte is not zero. A null `cell`, or a cell
 * with no periodic axis, is free space.
 */
typedef struct rgdesc_align_cloud_t {
  rgdesc_version_t version;
  uint64_t flags;
  size_t n_atoms;
  const double *positions;
  const uint32_t *species;
  const double *masses;
  const double *cell;
  uint8_t periodic[3];
  uint8_t _pad[5];
} rgdesc_align_cloud_t;

/**
 * Options of a fit. A null pointer has the same meaning as a value of
 * `rgdesc_align_fit_config_default`.
 *
 * Codes, and the zero value of each: center 0 centroid, 1 origin, 2 fixed;
 * motion 0 rigid, 1 translation; tie 0 nearest identity, 1 tolerance, 2 rank, 3 arbitrary;
 * parity 0 proper, 1 improper, 2 either; scale 0 fixed, 1 least squares, 2 symmetric;
 * periodic 0 translate and shift, 1 translate to the nearest image, 2 rotate, 3 ignore;
 * summation 0 compensated, 1 exact; residual 0 weighted, 1 unweighted;
 * solver 0 adaptive, 1 spectrum; degenerate 0 identity, 1 reject.
 * Parity 1 with motion 1 returns `RGDESC_ERR_INVALID_CONFIG`
 * (`invalid configuration: Parity::Improper with Motion::TranslationOnly; use Motion::Rigid`).
 * Parity 1 with periodic 0 or 1, when either cloud has a cell, returns
 * `invalid configuration: Parity::Improper with Periodic::Translate and a cell; use Periodic::Rotate`.
 * Without a cell, periodic 0 and 1 stay a free fit. Parity 0 and 2 are unchanged.
 * A cell counts only when its pointer is set and a periodic axis is set.
 * These statuses come from the library. The binding does not replace them.
 */
typedef struct rgdesc_align_fit_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  uint32_t center;
  uint32_t motion;
  uint32_t tie;
  uint32_t parity;
  uint32_t scale;
  uint32_t periodic;
  uint32_t summation;
  uint32_t residual;
  uint32_t solver;
  uint32_t degenerate;
  double tie_tolerance;
  double rank_point;
  double rank_axis;
  double fixed_reference[3];
  double fixed_mobile[3];
} rgdesc_align_fit_config_t;

/** The default fit. Every code is the zero value above. */
static inline rgdesc_align_fit_config_t rgdesc_align_fit_config_default(void) {
  rgdesc_align_fit_config_t config;
  config.version.major = RGDESC_ABI_MAJOR;
  config.version.minor = RGDESC_ABI_MINOR;
  config.flags = 0u;
  config.center = 0u;
  config.motion = 0u;
  config.tie = 0u;
  config.parity = 0u;
  config.scale = 0u;
  config.periodic = 0u;
  config.summation = 0u;
  config.residual = 0u;
  config.solver = 0u;
  config.degenerate = 0u;
  config.tie_tolerance = 0.0;
  config.rank_point = 0.0;
  config.rank_axis = 0.0;
  config.fixed_reference[0] = 0.0;
  config.fixed_reference[1] = 0.0;
  config.fixed_reference[2] = 0.0;
  config.fixed_mobile[0] = 0.0;
  config.fixed_mobile[1] = 0.0;
  config.fixed_mobile[2] = 0.0;
  return config;
}

/**
 * A map of the mobile cloud onto the reference:
 * `placed[column] = scale * sum_row (x[row] - mobile_center[row]) * rotation[3 * row + column] + reference_center[column]`.
 *
 * `rotation` is row-major. Fortran stores the same nine doubles, so
 * `rotation(column + 1, row + 1)` of a rank-2 array is `rotation[3 * row + column]`.
 * `quaternion` is the right-handed unit quaternion `[w, x, y, z]` of `R`, or of `-R` when
 * reflected. A quarter turn about z is `[sqrt(1/2), 0, 0, sqrt(1/2)]`.
 * `reflected` is nonzero when the map changes handedness.
 * `orientation` is 0 determined, 1 free about `axis`, 2 undetermined, 3 not a rotation.
 */
typedef struct rgdesc_align_fit_t {
  rgdesc_version_t version;
  uint64_t flags;
  double rotation[9];
  double quaternion[4];
  double scale;
  double reference_center[3];
  double mobile_center[3];
  double translation[3];
  double rmsd;
  double axis[3];
  uint8_t reflected;
  uint8_t orientation;
  uint8_t _pad[6];
} rgdesc_align_fit_t;

/**
 * Options of an assignment. A null pointer is the default.
 *
 * method 0 optimal, 1 shortest distance; cost 0 squared, 1 Euclidean;
 * solver 0 shortest paths, 1 crossover. `limit` is used when `has_limit` is nonzero.
 */
typedef struct rgdesc_align_assign_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  uint32_t method;
  uint32_t cost;
  uint32_t solver;
  uint32_t has_limit;
  double limit;
} rgdesc_align_assign_config_t;

/** Caller-owned buffers for the pairs of an assignment. */
typedef struct rgdesc_align_assign_out_t {
  rgdesc_version_t version;
  uint64_t flags;
  size_t *reference_index;
  size_t *mobile_index;
  double *distances;
  size_t capacity;
  size_t count;
  double total;
} rgdesc_align_assign_out_t;

/**
 * Options of a match. A null pointer is the default from `rgdesc_align_match_config_default`,
 * which is not the zero value: `kmax` is 1.8, `assignment` is shortest distance and `rounds` is 8.
 * A zeroed struct fails the version check. A valid match version with a zeroed
 * `fit` fails the same check on that fit. `kmax` 0 is reached only when `fit.version`
 * is valid too, and then returns `RGDESC_ERR_INVALID_CONFIG`
 * (`invalid configuration: kmax`). It is not replaced by 1.8.
 * `assignment` 0 is optimal, and `rounds` 0 requests no alternate round. Neither is
 * rewritten to the default. Both are accepted once `kmax` is above 1.
 *
 * search 0 global, 1 local, 2 seeded; anchors 0 automatic, 1 centroid, 2 the listed atoms;
 * assignment 0 optimal, 1 shortest distance; score 0 Hausdorff, 1 RMSD;
 * refine 0 alternate for `rounds`, 1 once, 2 none; guard 0 fixed order, 1 off.
 * `extra_frames` is nonzero when the search may use further bases.
 * `accept` and `budget` apply when the matching `has_` field is nonzero.
 * An empty anchor list leaves that side automatic.
 * The anchor lists are read only when `anchors` is 2.
 */
typedef struct rgdesc_align_match_config_t {
  rgdesc_version_t version;
  uint64_t flags;
  double kmax;
  double accept;
  uint64_t budget;
  uint32_t search;
  uint32_t anchors;
  uint32_t assignment;
  uint32_t score;
  uint32_t refine;
  uint32_t rounds;
  uint32_t guard;
  uint32_t has_accept;
  uint32_t has_budget;
  uint32_t extra_frames;
  const size_t *anchor_reference;
  size_t n_anchor_reference;
  const size_t *anchor_mobile;
  size_t n_anchor_mobile;
  rgdesc_align_fit_config_t fit;
} rgdesc_align_match_config_t;

/** The default match. A null config means this value, not `rgdesc_align_match_config_published`. */
static inline rgdesc_align_match_config_t rgdesc_align_match_config_default(void) {
  rgdesc_align_match_config_t config;
  config.version.major = RGDESC_ABI_MAJOR;
  config.version.minor = RGDESC_ABI_MINOR;
  config.flags = 0u;
  config.kmax = 1.8;
  config.accept = 0.0;
  config.budget = 0u;
  config.search = 0u;
  config.anchors = 0u;
  config.assignment = 1u;
  config.score = 0u;
  config.refine = 0u;
  config.rounds = 8u;
  config.guard = 0u;
  config.has_accept = 0u;
  config.has_budget = 0u;
  config.extra_frames = 0u;
  config.anchor_reference = 0;
  config.n_anchor_reference = 0u;
  config.anchor_mobile = 0;
  config.n_anchor_mobile = 0u;
  config.fit = rgdesc_align_fit_config_default();
  return config;
}

/** Seeded alignment of scrambled endpoints. The cell is ignored. */
static inline rgdesc_align_match_config_t rgdesc_align_match_config_endpoints(void) {
  rgdesc_align_match_config_t config = rgdesc_align_match_config_default();
  config.search = 2u;
  config.fit.periodic = 3u;
  return config;
}

/** Local alignment of endpoints that share a frame. */
static inline rgdesc_align_match_config_t rgdesc_align_match_config_local_endpoints(void) {
  rgdesc_align_match_config_t config = rgdesc_align_match_config_default();
  config.search = 1u;
  config.assignment = 0u;
  config.fit.periodic = 1u;
  return config;
}

/** The like for like setting: one refit, no guard, either parity, no cell. */
static inline rgdesc_align_match_config_t rgdesc_align_match_config_published(void) {
  rgdesc_align_match_config_t config = rgdesc_align_match_config_default();
  config.refine = 1u;
  config.guard = 1u;
  config.fit.parity = 2u;
  config.fit.periodic = 3u;
  return config;
}

/** Caller-owned buffers for a match. `source` is 0 search, 1 the input order. */
typedef struct rgdesc_align_match_out_t {
  rgdesc_version_t version;
  uint64_t flags;
  rgdesc_align_fit_t fit;
  size_t *reference_index;
  size_t *mobile_index;
  double *distances;
  size_t capacity;
  size_t count;
  double hausdorff;
  size_t evaluated;
  uint32_t source;
  uint32_t _pad;
} rgdesc_align_match_out_t;

/**
 * Fit `mobile` onto `reference`.
 *
 * @param reference Cloud that stays in place.
 * @param mobile Cloud placed onto `reference`.
 * @param config Null for the default.
 * @param out Caller-owned result.
 */
rgdesc_status_t rgdesc_align_fit(
    const rgdesc_align_cloud_t *reference,
    const rgdesc_align_cloud_t *mobile,
    const rgdesc_align_fit_config_t *config,
    rgdesc_align_fit_t *out);

/**
 * Places of `n_atoms` mobile points. `mobile` and `out` hold `3 * n_atoms` doubles.
 * A count of zero does not read `mobile` or write `out`, and either pointer may be null.
 */
rgdesc_status_t rgdesc_align_apply(
    const rgdesc_align_fit_t *fit,
    const double *mobile,
    size_t n_atoms,
    double *out);

/**
 * RMSD of the two clouds. `mode` 0 fits them first and `mode` 1 uses the coordinates as given.
 */
rgdesc_status_t rgdesc_align_rmsd(
    const rgdesc_align_cloud_t *reference,
    const rgdesc_align_cloud_t *mobile,
    const rgdesc_align_fit_config_t *config,
    uint32_t mode,
    double *out);

/**
 * Fit every frame onto `reference`. Each frame has `reference->n_atoms` points, packed `x, y, z`.
 * Species, masses and the cell come from `reference`.
 * A count of zero does not read `frames` or write `out`, and either pointer may be null.
 */
rgdesc_status_t rgdesc_align_fit_batch(
    const rgdesc_align_cloud_t *reference,
    const double *frames,
    size_t n_frames,
    const rgdesc_align_fit_config_t *config,
    rgdesc_align_fit_t *out);

/**
 * Row-major RMSD matrix of `n_frames` frames of `n_atoms` points. `mode` is the same as for
 * `rgdesc_align_rmsd`. `out` holds `n_frames * n_frames` doubles.
 * A count of zero does not read `frames` or write `out`, and either pointer may be null.
 */
rgdesc_status_t rgdesc_align_rmsd_matrix(
    const double *frames,
    size_t n_frames,
    size_t n_atoms,
    const rgdesc_align_fit_config_t *config,
    uint32_t mode,
    double *out);

/**
 * Pairs of atoms within each species. The caller sets the three buffers and `capacity`.
 * `count` and `total` are written on success. A short buffer returns `RGDESC_ERR_DIM_MISMATCH`,
 * sets `count` to the number of pairs required, and leaves the buffers and `total` unchanged.
 */
rgdesc_status_t rgdesc_align_assign(
    const rgdesc_align_cloud_t *reference,
    const rgdesc_align_cloud_t *mobile,
    const rgdesc_align_assign_config_t *config,
    rgdesc_align_assign_out_t *out);

/**
 * Whether the clouds hold the same atoms within `tolerance`. `rule` 0 is optimal and 1 is index first.
 * `out` receives 1 or 0.
 */
rgdesc_status_t rgdesc_align_identical(
    const rgdesc_align_cloud_t *reference,
    const rgdesc_align_cloud_t *mobile,
    double tolerance,
    uint32_t rule,
    uint8_t *out);

/**
 * Match `mobile` onto `reference`. A null `config` is `rgdesc_align_match_config_default`.
 * A short buffer returns `RGDESC_ERR_DIM_MISMATCH`, sets `count` to the number of pairs
 * required, and leaves the fit and the index buffers unchanged.
 */
rgdesc_status_t rgdesc_align_match(
    const rgdesc_align_cloud_t *reference,
    const rgdesc_align_cloud_t *mobile,
    const rgdesc_align_match_config_t *config,
    rgdesc_align_match_out_t *out);

#ifdef __cplusplus
}
#endif

#endif /* RGDESC_H */
