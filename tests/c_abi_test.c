#include "rgdesc.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_ok(rgdesc_status_t st, const char *ctx) {
  if (st != RGDESC_OK) {
    fprintf(stderr, "FAIL [%s]: status=%d msg=%s\n", ctx, (int)st, rgdesc_last_error());
    exit(1);
  }
}

static void require_cond(int cond, const char *ctx, const char *label) {
  if (!cond) {
    fprintf(stderr, "FAIL [%s:%s]\n", label, ctx);
    exit(1);
  }
}

static void check_fd_jacobian_and_adjoint(
    const rgdesc_plan_t *plan,
    const double *pos_in,
    size_t n_atoms,
    const uint32_t *species,
    const uint8_t *moving_mask,
    double tol) {
  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = n_atoms;
  sys.positions = pos_in;
  sys.atomic_numbers = species;
  sys.moving_mask = moving_mask;

  size_t dim = 0;
  check_ok(rgdesc_plan_dim(plan, &sys, &dim), "plan_dim");
  assert(dim > 0);

  size_t n_mov = 0;
  for (size_t i = 0; i < n_atoms; ++i) {
    if (moving_mask == NULL || moving_mask[i] != 0u) {
      ++n_mov;
    }
  }
  size_t n_dof = 3u * n_mov;

  double *desc = (double *)calloc(dim, sizeof(double));
  double *desc2 = (double *)calloc(dim, sizeof(double));
  double *jac = (double *)calloc(dim * n_dof, sizeof(double));
  assert(desc != NULL && desc2 != NULL && jac != NULL);

  check_ok(rgdesc_eval(plan, &sys, desc, dim), "eval");
  check_ok(
      rgdesc_eval_jacobian(plan, &sys, desc2, dim, jac, dim * n_dof),
      "eval_jacobian");

  for (size_t r = 0; r < dim; ++r) {
    assert(fabs(desc[r] - desc2[r]) < 1e-12);
  }

  /* Central finite-difference Jacobian verification */
  double *pos_buf = (double *)malloc(3u * n_atoms * sizeof(double));
  double *vp = (double *)calloc(dim, sizeof(double));
  double *vm = (double *)calloc(dim, sizeof(double));
  assert(pos_buf != NULL && vp != NULL && vm != NULL);
  memcpy(pos_buf, pos_in, 3u * n_atoms * sizeof(double));

  const double h = 1e-6;
  size_t mov_slot = 0;
  for (size_t a = 0; a < n_atoms; ++a) {
    if (moving_mask != NULL && moving_mask[a] == 0u) {
      continue;
    }
    for (size_t ax = 0; ax < 3u; ++ax) {
      double orig = pos_buf[3u * a + ax];
      sys.positions = pos_buf;

      pos_buf[3u * a + ax] = orig + h;
      check_ok(rgdesc_eval(plan, &sys, vp, dim), "eval +h");

      pos_buf[3u * a + ax] = orig - h;
      check_ok(rgdesc_eval(plan, &sys, vm, dim), "eval -h");

      pos_buf[3u * a + ax] = orig;

      size_t col = 3u * mov_slot + ax;
      for (size_t r = 0; r < dim; ++r) {
        double fd = (vp[r] - vm[r]) / (2.0 * h);
        double analytic = jac[r * n_dof + col];
        double err = fabs(analytic - fd);
        if (err >= tol * (1.0 + fabs(fd))) {
          fprintf(
              stderr,
              "FD mismatch at [%zu,%zu]: analytic=%.12g fd=%.12g err=%.12g\n",
              r,
              col,
              analytic,
              fd,
              err);
          exit(1);
        }
      }
    }
    ++mov_slot;
  }

  /* JVP / VJP adjoint identity: <J v, u> == <v, J^T u> */
  sys.positions = pos_in;
  double *v = (double *)calloc(n_dof, sizeof(double));
  double *u = (double *)calloc(dim, sizeof(double));
  double *jv = (double *)calloc(dim, sizeof(double));
  double *jtu = (double *)calloc(n_dof, sizeof(double));
  assert(v != NULL && u != NULL && jv != NULL && jtu != NULL);

  for (size_t c = 0; c < n_dof; ++c) {
    v[c] = sin(0.31 * (double)(c + 1));
  }
  for (size_t r = 0; r < dim; ++r) {
    u[r] = cos(0.47 * (double)(r + 1));
  }

  check_ok(rgdesc_jvp(plan, &sys, v, n_dof, jv, dim), "jvp");
  check_ok(rgdesc_vjp(plan, &sys, u, dim, jtu, n_dof), "vjp");

  double lhs = 0.0;
  double rhs = 0.0;
  for (size_t r = 0; r < dim; ++r) {
    lhs += jv[r] * u[r];
    /* Also verify JVP matches dense J * v */
    double dense_jv = 0.0;
    for (size_t c = 0; c < n_dof; ++c) {
      dense_jv += jac[r * n_dof + c] * v[c];
    }
    assert(fabs(jv[r] - dense_jv) < 1e-11 * (1.0 + fabs(dense_jv)));
  }
  for (size_t c = 0; c < n_dof; ++c) {
    rhs += v[c] * jtu[c];
  }
  assert(fabs(lhs - rhs) < 1e-11 * (1.0 + fabs(lhs)));

  free(jtu);
  free(jv);
  free(u);
  free(v);
  free(vm);
  free(vp);
  free(pos_buf);
  free(jac);
  free(desc2);
  free(desc);
}

static void test_oas_sample_count(void) {
  require_cond(rgdesc_oas_sample_count(4000, 6, 0, 0) == 15, "free pairs", "oas");
  require_cond(rgdesc_oas_sample_count(15, 6, 0, 0) == 15, "free exact", "oas");
  require_cond(rgdesc_oas_sample_count(7, 6, 0, 0) == 7, "free below cap", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 2, 0) == 14, "two frozen", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 3, 0) == 12, "three frozen", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 1, 0) == 15, "one frozen", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 6, 0) == 0, "all frozen", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 0, 1) == 4000, "periodic", "oas");
  require_cond(rgdesc_oas_sample_count(4000, 6, 2, 1) == 4000, "periodic frozen", "oas");
  require_cond(rgdesc_oas_sample_count(0, 1, 0, 0) == 1, "one atom", "oas");
  require_cond(rgdesc_oas_sample_count(9, 1, 0, 0) == 9, "one atom rows", "oas");
  require_cond(rgdesc_oas_sample_count(0, 1, 0, 1) == 0, "periodic one atom", "oas");
}

static void test_abi_and_errors(void) {
  rgdesc_version_t ver = rgdesc_abi_version();
  assert(ver.major == RGDESC_ABI_MAJOR);
  assert(ver.minor == RGDESC_ABI_MINOR);

  rgdesc_plan_t *plan = NULL;
  assert(rgdesc_plan_create_soap(NULL, &plan) == RGDESC_ERR_NULL);
  assert(plan == NULL);
  assert(strlen(rgdesc_last_error()) > 0u);

  rgdesc_soap_config_t bad = rgdesc_soap_config_default();
  bad.version.major = RGDESC_ABI_MAJOR + 99u;
  assert(rgdesc_plan_create_soap(&bad, &plan) == RGDESC_ERR_ABI_MISMATCH);
  assert(plan == NULL);

  rgdesc_plan_destroy(NULL);
}

static void test_soap_and_dlpack(void) {
  const double pos[9] = {
      0.0, 0.0, 0.0,
      1.15, 0.05, -0.02,
      -1.06, 0.12, 0.08,
  };
  const uint32_t species[3] = {6u, 7u, 1u};
  const uint32_t vocab1[3] = {1u, 6u, 7u};
  const uint32_t vocab2[3] = {7u, 1u, 6u};

  rgdesc_soap_config_t cfg = rgdesc_soap_config_default();
  cfg.cutoff = 4.0;
  cfg.smoothing_width = 0.5;
  cfg.gaussian_width = 0.35;
  cfg.max_radial = 4u;
  cfg.max_angular = 3u;
  cfg.radial_basis = RGDESC_RADIAL_GTO;
  cfg.aggregation = RGDESC_AGG_SYSTEM_MEAN;
  cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
  cfg.species_vocab = vocab1;
  cfg.n_species = 3u;

  rgdesc_plan_t *plan1 = NULL;
  check_ok(rgdesc_plan_create_soap(&cfg, &plan1), "create_soap 1");

  cfg.species_vocab = vocab2;
  rgdesc_plan_t *plan2 = NULL;
  check_ok(rgdesc_plan_create_soap(&cfg, &plan2), "create_soap 2");

  char hex1[65];
  char hex2[65];
  check_ok(rgdesc_plan_digest_hex(plan1, hex1), "digest 1");
  check_ok(rgdesc_plan_digest_hex(plan2, hex2), "digest 2");
  assert(strlen(hex1) == 64u);
  assert(strcmp(hex1, hex2) == 0);

  check_fd_jacobian_and_adjoint(plan1, pos, 3u, species, NULL, 1e-6);

  /* DLPack export check */
  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = 3u;
  sys.positions = pos;
  sys.atomic_numbers = species;

  size_t dim = 0;
  check_ok(rgdesc_plan_dim(plan1, &sys, &dim), "soap dim");
  double *desc = (double *)calloc(dim, sizeof(double));
  assert(desc != NULL);
  check_ok(rgdesc_eval(plan1, &sys, desc, dim), "soap eval");

  struct DLManagedTensor *tensor = NULL;
  check_ok(rgdesc_eval_dlpack(plan1, &sys, &tensor), "soap eval_dlpack");
  assert(tensor != NULL);
  assert(tensor->dl_tensor.ndim == 1);
  assert(tensor->dl_tensor.shape != NULL);
  assert(tensor->dl_tensor.shape[0] == (int64_t)dim);
  assert(tensor->dl_tensor.device.device_type == kDLCPU);
  assert(tensor->dl_tensor.device.device_id == 0);
  assert(tensor->dl_tensor.dtype.code == (uint8_t)kDLFloat);
  assert(tensor->dl_tensor.dtype.bits == 64);
  assert(tensor->dl_tensor.dtype.lanes == 1);
  assert(tensor->dl_tensor.byte_offset == 0u);

  const double *tdata = (const double *)tensor->dl_tensor.data;
  assert(tdata != NULL);
  for (size_t i = 0; i < dim; ++i) {
    assert(fabs(tdata[i] - desc[i]) < 1e-12);
  }
  assert(tensor->deleter != NULL);
  tensor->deleter(tensor);

  free(desc);
  rgdesc_plan_destroy(plan2);
  rgdesc_plan_destroy(plan1);
}

static void test_ace_pair_steinhardt(void) {
  const double pos[12] = {
      0.0, 0.0, 0.0,
      1.3, 0.2, -0.1,
      -0.4, 1.4, 0.5,
      0.2, -0.6, 1.5,
  };
  const uint8_t mask[4] = {1u, 1u, 1u, 0u};

  /* ACE */
  rgdesc_ace_config_t ace_cfg = rgdesc_ace_config_default();
  ace_cfg.cutoff = 3.5;
  ace_cfg.max_radial = 3u;
  ace_cfg.max_angular = 3u;
  ace_cfg.radial_basis = RGDESC_RADIAL_CHEBYSHEV;
  rgdesc_plan_t *ace_plan = NULL;
  check_ok(rgdesc_plan_create_ace(&ace_cfg, &ace_plan), "create_ace");
  check_fd_jacobian_and_adjoint(ace_plan, pos, 4u, NULL, mask, 1e-6);
  rgdesc_plan_destroy(ace_plan);

  /* Inverse distance */
  rgdesc_pair_config_t pair_cfg = rgdesc_pair_config_default();
  rgdesc_plan_t *inv_plan = NULL;
  check_ok(rgdesc_plan_create_invdist(&pair_cfg, &inv_plan), "create_invdist");
  check_fd_jacobian_and_adjoint(inv_plan, pos, 4u, NULL, mask, 1e-6);
  rgdesc_plan_destroy(inv_plan);

  /* Morse pair */
  rgdesc_plan_t *morse_plan = NULL;
  check_ok(rgdesc_plan_create_morse(&pair_cfg, &morse_plan), "create_morse");
  check_fd_jacobian_and_adjoint(morse_plan, pos, 4u, NULL, mask, 1e-6);
  rgdesc_plan_destroy(morse_plan);

  /* Pair, angular and chiral features: the mirror image differs in the sign of the last one */
  rgdesc_pair_angular_chiral_config_t pac_cfg = rgdesc_pair_angular_chiral_config_default();
  pac_cfg.cutoff = 3.5;
  pac_cfg.n_radial_bins = 6u;
  pac_cfg.n_angular_bins = 4u;
  rgdesc_plan_t *pac_plan = NULL;
  check_ok(
      rgdesc_plan_create_pair_angular_chiral(&pac_cfg, &pac_plan), "create_pair_angular_chiral");
  check_fd_jacobian_and_adjoint(pac_plan, pos, 4u, NULL, mask, 1e-6);

  double mirrored[12];
  for (size_t k = 0; k < 12u; ++k) {
    mirrored[k] = k % 3u == 0u ? -pos[k] : pos[k];
  }
  double values[11];
  double mirrored_values[11];
  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = 4u;
  sys.positions = pos;
  check_ok(rgdesc_eval(pac_plan, &sys, values, 11u), "eval pair_angular_chiral");
  sys.positions = mirrored;
  check_ok(rgdesc_eval(pac_plan, &sys, mirrored_values, 11u), "eval mirror image");
  for (size_t r = 0; r < 10u; ++r) {
    require_cond(fabs(mirrored_values[r] - values[r]) < 1e-14, "same bins", "mirror image");
  }
  require_cond(fabs(values[10]) > 1e-3, "chiral moment", "mirror image");
  require_cond(fabs(mirrored_values[10] + values[10]) < 1e-14, "other sign", "mirror image");
  rgdesc_plan_destroy(pac_plan);

  /* Steinhardt q_l and qbar_l */
  const uint32_t l_vals[2] = {4u, 6u};
  rgdesc_steinhardt_config_t st_cfg = rgdesc_steinhardt_config_default();
  st_cfg.cutoff = 3.0;
  st_cfg.smoothing_width = 0.5;
  st_cfg.aggregation = RGDESC_AGG_SYSTEM_MEAN;
  st_cfg.l_values = l_vals;
  st_cfg.n_l_values = 2u;
  st_cfg.averaged_qbar = 0u;

  rgdesc_plan_t *st_ql = NULL;
  check_ok(rgdesc_plan_create_steinhardt(&st_cfg, &st_ql), "create_steinhardt ql");
  check_fd_jacobian_and_adjoint(st_ql, pos, 4u, NULL, NULL, 1e-6);
  rgdesc_plan_destroy(st_ql);

  st_cfg.averaged_qbar = 1u;
  rgdesc_plan_t *st_qbar = NULL;
  check_ok(rgdesc_plan_create_steinhardt(&st_cfg, &st_qbar), "create_steinhardt qbar");
  check_fd_jacobian_and_adjoint(st_qbar, pos, 4u, NULL, NULL, 1e-6);
  rgdesc_plan_destroy(st_qbar);
}

static void test_sparse_environments(void) {
  /* The second atom is frozen, and the last one is out of range of all others. */
  const double pos[12] = {
      0.0, 0.0, 0.0,
      1.15, 0.05, -0.02,
      -1.06, 0.12, 0.08,
      0.0, 20.0, 0.0,
  };
  const uint32_t species[4] = {6u, 7u, 1u, 8u};
  const uint8_t mask[4] = {1u, 0u, 1u, 1u};
  const size_t offsets[5] = {0u, 2u, 4u, 6u, 7u};
  const size_t support[7] = {0u, 1u, 0u, 1u, 0u, 1u, 2u};
  const size_t n_dof = 9u;

  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = 4u;
  sys.positions = pos;
  sys.atomic_numbers = species;
  sys.moving_mask = mask;

  rgdesc_soap_config_t cfg = rgdesc_soap_config_default();
  cfg.max_radial = 3u;
  cfg.max_angular = 2u;
  cfg.normalization = RGDESC_NORM_L2_UNIT;
  rgdesc_plan_t *mean = NULL;
  check_ok(rgdesc_plan_create_soap(&cfg, &mean), "create_soap mean");
  cfg.aggregation = RGDESC_AGG_PER_ATOM;
  rgdesc_plan_t *rows = NULL;
  check_ok(rgdesc_plan_create_soap(&cfg, &rows), "create_soap rows");

  size_t dim = 0u;
  check_ok(rgdesc_plan_dim(rows, &sys, &dim), "plan_dim rows");
  double *desc = (double *)calloc(dim, sizeof(double));
  double *jac = (double *)calloc(dim * n_dof, sizeof(double));
  double *filled = (double *)calloc(dim * n_dof, sizeof(double));
  require_cond(desc != NULL && jac != NULL && filled != NULL, "allocation", "sparse");
  check_ok(rgdesc_eval_jacobian(rows, &sys, desc, dim, jac, dim * n_dof), "eval_jacobian rows");

  rgdesc_sparse_t *sparse = NULL;
  check_ok(rgdesc_eval_sparse(mean, &sys, &sparse), "eval_sparse");
  const size_t d = sparse->d_atom;
  require_cond(sparse->version.major == RGDESC_ABI_MAJOR, "version", "sparse");
  require_cond(sparse->n_centers == 4u && 4u * d == dim, "features", "sparse");
  require_cond(sparse->n_blocks == 7u, "blocks", "sparse");
  require_cond(memcmp(sparse->support_offsets, offsets, sizeof offsets) == 0, "offsets", "sparse");
  require_cond(memcmp(sparse->support, support, sizeof support) == 0, "support", "sparse");
  for (size_t c = 0; c < 4u; ++c) {
    require_cond(sparse->center_indices[c] == c, "centre", "sparse");
    require_cond(sparse->center_species[c] == species[c], "species", "sparse");
    for (size_t b = offsets[c]; b < offsets[c + 1u]; ++b) {
      for (size_t xyz = 0; xyz < 3u; ++xyz) {
        for (size_t f = 0; f < d; ++f) {
          filled[(c * d + f) * n_dof + 3u * support[b] + xyz] =
              sparse->blocks[(3u * b + xyz) * d + f];
        }
      }
    }
  }
  for (size_t k = 0; k < dim; ++k) {
    require_cond(sparse->features[k] == desc[k], "values of the rows", "sparse");
  }
  for (size_t k = 0; k < dim * n_dof; ++k) {
    require_cond(filled[k] == jac[k], "blocks fill the dense Jacobian", "sparse");
  }
  rgdesc_sparse_free(sparse);
  rgdesc_sparse_free(NULL);

  /* A family without sparse environments leaves NULL. */
  const rgdesc_pair_config_t pair_cfg = rgdesc_pair_config_default();
  rgdesc_plan_t *morse = NULL;
  check_ok(rgdesc_plan_create_morse(&pair_cfg, &morse), "create_morse");
  require_cond(
      rgdesc_eval_sparse(morse, &sys, &sparse) == RGDESC_ERR_INVALID_CONFIG, "morse", "sparse");
  require_cond(sparse == NULL, "NULL after an error", "sparse");

  rgdesc_plan_destroy(morse);
  free(filled);
  free(jac);
  free(desc);
  rgdesc_plan_destroy(rows);
  rgdesc_plan_destroy(mean);
}

static void test_ini_and_toml_parsers(void) {
  const double pos[9] = {
      0.0, 0.0, 0.0,
      1.2, 0.1, 0.0,
      -0.8, 0.9, 0.2,
  };

  rgdesc_soap_config_t wire_cfg = rgdesc_soap_config_default();
  wire_cfg.cutoff = 3.8;
  wire_cfg.smoothing_width = 0.5;
  wire_cfg.gaussian_width = 0.35;
  wire_cfg.max_radial = 4u;
  wire_cfg.max_angular = 3u;
  size_t capnp_len = 0u;
  check_ok(
      rgdesc_soap_config_to_capnp(&wire_cfg, NULL, 0u, &capnp_len),
      "soap_config_to_capnp(size)");
  assert(capnp_len > 0u);
  uint8_t *capnp_buf = (uint8_t *)malloc(capnp_len);
  assert(capnp_buf != NULL);
  check_ok(
      rgdesc_soap_config_to_capnp(&wire_cfg, capnp_buf, capnp_len, &capnp_len),
      "soap_config_to_capnp(encode)");
  rgdesc_plan_t *capnp_plan = NULL;
  check_ok(rgdesc_plan_from_capnp(capnp_buf, capnp_len, &capnp_plan), "plan_from_capnp");
  check_fd_jacobian_and_adjoint(capnp_plan, pos, 3u, NULL, NULL, 1e-6);
  rgdesc_plan_destroy(capnp_plan);
  free(capnp_buf);
}

static void test_pullback_and_active_atoms(void) {
  const double jac[12] = {
      1.0, 0.0, 0.0, -1.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0, -1.0, 0.0,
  };
  const double desired[2] = {0.4, -0.2};
  const uint8_t frozen[6] = {0u, 0u, 1u, 0u, 0u, 1u};
  rgdesc_pullback_config_t cfg = rgdesc_pullback_config_default();
  cfg.damping = 1e-4;
  cfg.trust_radius = 10.0;
  cfg.length_scale = 1.0;

  double step[6] = {0.0};
  double residual = 0.0;
  uint8_t clipped = 1u;
  check_ok(
      rgdesc_pullback(
          jac, 2u, 6u, desired, NULL, frozen, 1u, &cfg, step, &residual, &clipped),
      "pullback");
  assert(step[2] == 0.0 && step[5] == 0.0);
  assert(fabs(step[0] + step[3]) < 1e-12);
  assert(fabs(step[1] + step[4]) < 1e-12);
  assert(residual < 1e-3);
  assert(clipped == 0u);

  /* Active-atom selection (single-frame + two-frame) */
  const size_t n_atoms = 20u;
  const size_t d_atom = 4u;
  double a[80];
  double b[80];
  memset(a, 0, sizeof(a));
  memset(b, 0, sizeof(b));
  for (size_t i = 0; i < 19u; ++i) {
    double eps = (double)i * 1e-3;
    a[i * d_atom + 0u] = 1.0 + eps;
    a[i * d_atom + 1u] = 2.0 - eps;
    b[i * d_atom + 0u] = 1.0;
    b[i * d_atom + 1u] = 2.0;
  }
  a[19u * d_atom + 0u] = 5.0;
  a[19u * d_atom + 1u] = 6.0;
  b[19u * d_atom + 0u] = 1.0;
  b[19u * d_atom + 1u] = 2.0;

  uint8_t mask[20];
  double scores[20];
  check_ok(
      rgdesc_active_atoms(a, NULL, n_atoms, d_atom, 3.0, mask, scores),
      "active_atoms single");
  assert(mask[19] == 1u);
  assert(scores[19] > 3.0);

  check_ok(
      rgdesc_active_atoms(a, b, n_atoms, d_atom, 3.0, mask, scores),
      "active_atoms diff");
  assert(mask[19] == 1u);
  assert(scores[19] > 3.0);
}

static void center_tangent_c(const double *raw, double *out, size_t n_atoms) {
  for (size_t ax = 0u; ax < 3u; ++ax) {
    double mean = 0.0;
    for (size_t a = 0u; a < n_atoms; ++a) {
      mean += raw[3u * a + ax];
    }
    mean /= (double)n_atoms;
    for (size_t a = 0u; a < n_atoms; ++a) {
      out[3u * a + ax] = raw[3u * a + ax] - mean;
    }
  }
}

static void apply_sym_hess_c(const double *vec_in, double *out, size_t n_dof) {
  for (size_t i = 0u; i < n_dof; ++i) {
    double acc = 0.0;
    for (size_t j = 0u; j < n_dof; ++j) {
      double a_ij = ((i == j) ? 2.0 : 0.0) +
          0.25 * cos(0.43 * (double)((i + 1u) * (j + 1u)));
      acc += a_ij * vec_in[j];
    }
    out[i] = acc;
  }
}

static void verify_second_order_and_metric(
    const rgdesc_plan_t *plan,
    const double *pos,
    size_t n_atoms,
    const uint32_t *species,
    const char *label) {
  const double eps = DBL_EPSILON;
  /* 2^12 * eps (~9.09e-13 < 1e-12) for exact bilinear / adjoint identities. */
  const double tol_dual = ldexp(eps, 12);
  /* 2^16 * eps (~1.46e-11) for Cholesky-factored pullback metric identities. */
  const double tol_solve = ldexp(eps, 16);
  /* O(eps^(1/3)) optimal central FD step and derived FD tolerance. */
  const double fd_step = 0.25 * cbrt(eps);
  const double tol_fd = 4.0 * cbrt(eps);

  require_cond(rgdesc_supports_second_order(plan) == 1, "supports_second_order", label);

  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = n_atoms;
  sys.positions = pos;
  sys.atomic_numbers = species;

  size_t dim = 0u;
  check_ok(rgdesc_plan_dim(plan, &sys, &dim), "plan_dim (2nd order)");
  require_cond(dim > 0u, "dim > 0", label);

  const size_t n_dof = 3u * n_atoms;
  double *u = (double *)calloc(n_dof, sizeof(double));
  double *v = (double *)calloc(n_dof, sizeof(double));
  double *w_tan = (double *)calloc(n_dof, sizeof(double));
  double *u_raw = (double *)calloc(n_dof, sizeof(double));
  double *v_raw = (double *)calloc(n_dof, sizeof(double));
  double *w_raw = (double *)calloc(n_dof, sizeof(double));
  double *u2 = (double *)calloc(n_dof, sizeof(double));
  double *v2 = (double *)calloc(n_dof, sizeof(double));
  double *d2_uv = (double *)calloc(dim, sizeof(double));
  double *d2_vu = (double *)calloc(dim, sizeof(double));
  double *pos_p = (double *)calloc(n_dof, sizeof(double));
  double *pos_m = (double *)calloc(n_dof, sizeof(double));
  double *jvp_p = (double *)calloc(dim, sizeof(double));
  double *jvp_m = (double *)calloc(dim, sizeof(double));
  double *w_desc = (double *)calloc(dim, sizeof(double));
  double *hwv = (double *)calloc(n_dof, sizeof(double));
  double *euc_grad = (double *)calloc(n_dof, sizeof(double));
  double *rgrad = (double *)calloc(n_dof, sizeof(double));
  double *gamma_uv = (double *)calloc(n_dof, sizeof(double));
  double *gamma_vu = (double *)calloc(n_dof, sizeof(double));
  double *gamma_vv = (double *)calloc(n_dof, sizeof(double));
  double *gamma_vw = (double *)calloc(n_dof, sizeof(double));
  double *step_retr = (double *)calloc(n_dof, sizeof(double));
  double *step_null_opt = (double *)calloc(n_dof, sizeof(double));
  double *pt_vec = (double *)calloc(n_dof, sizeof(double));
  double *hu = (double *)calloc(n_dof, sizeof(double));
  double *hv = (double *)calloc(n_dof, sizeof(double));
  double *rhvp_u = (double *)calloc(n_dof, sizeof(double));
  double *rhvp_v = (double *)calloc(n_dof, sizeof(double));
  double *custom_w = (double *)calloc(dim, sizeof(double));
  uint8_t *frozen = (uint8_t *)calloc(n_dof, sizeof(uint8_t));
  double *gamma_f = (double *)calloc(n_dof, sizeof(double));
  double *v_small = (double *)calloc(n_dof, sizeof(double));
  double *v_large = (double *)calloc(n_dof, sizeof(double));
  double *v_zero = (double *)calloc(n_dof, sizeof(double));
  double *u_twice = (double *)calloc(n_dof, sizeof(double));
  double *step_adap = (double *)calloc(n_dof, sizeof(double));
  double *step_adap_null = (double *)calloc(n_dof, sizeof(double));

  require_cond(
      u != NULL && v != NULL && w_tan != NULL && u_raw != NULL && v_raw != NULL &&
          w_raw != NULL && u2 != NULL && v2 != NULL && d2_uv != NULL && d2_vu != NULL &&
          pos_p != NULL && pos_m != NULL && jvp_p != NULL && jvp_m != NULL &&
          w_desc != NULL && hwv != NULL && euc_grad != NULL && rgrad != NULL &&
          gamma_uv != NULL && gamma_vu != NULL && gamma_vv != NULL && gamma_vw != NULL &&
          step_retr != NULL && step_null_opt != NULL && pt_vec != NULL && hu != NULL &&
          hv != NULL && rhvp_u != NULL && rhvp_v != NULL && custom_w != NULL &&
          frozen != NULL && gamma_f != NULL && v_small != NULL && v_large != NULL &&
          v_zero != NULL && u_twice != NULL && step_adap != NULL && step_adap_null != NULL,
      "calloc",
      label);

  for (size_t i = 0u; i < n_dof; ++i) {
    u_raw[i] = 0.25 * sin(0.71 * (double)(i + 1u));
    v_raw[i] = 0.25 * cos(1.13 * (double)(i + 1u));
    w_raw[i] = 0.25 * sin(1.79 * (double)(i + 1u) + 0.5);
    euc_grad[i] = cos(0.53 * (double)(i + 1u));
  }
  center_tangent_c(u_raw, u, n_atoms);
  center_tangent_c(v_raw, v, n_atoms);
  center_tangent_c(w_raw, w_tan, n_atoms);

  /* 1. Directional second derivative: Schwarz symmetry + central FD vs JVP */
  check_ok(
      rgdesc_directional_second_derivative(plan, &sys, u, v, n_dof, d2_uv, dim),
      "directional_second_derivative(u, v)");
  check_ok(
      rgdesc_directional_second_derivative(plan, &sys, v, u, n_dof, d2_vu, dim),
      "directional_second_derivative(v, u)");
  for (size_t r = 0u; r < dim; ++r) {
    require_cond(isfinite(d2_uv[r]), "d2_uv finite", label);
    require_cond(
        fabs(d2_uv[r] - d2_vu[r]) <= tol_dual * (1.0 + fabs(d2_uv[r])),
        "d2 bilinear symmetry",
        label);
  }

  for (size_t i = 0u; i < n_dof; ++i) {
    pos_p[i] = pos[i] + fd_step * u[i];
    pos_m[i] = pos[i] - fd_step * u[i];
  }
  rgdesc_system_t sys_p = sys;
  rgdesc_system_t sys_m = sys;
  sys_p.positions = pos_p;
  sys_m.positions = pos_m;
  check_ok(rgdesc_jvp(plan, &sys_p, v, n_dof, jvp_p, dim), "jvp(+h)");
  check_ok(rgdesc_jvp(plan, &sys_m, v, n_dof, jvp_m, dim), "jvp(-h)");
  for (size_t r = 0u; r < dim; ++r) {
    double fd = (jvp_p[r] - jvp_m[r]) / (2.0 * fd_step);
    require_cond(
        fabs(d2_uv[r] - fd) <= tol_fd * (1.0 + fabs(fd)),
        "d2 central FD vs JVP",
        label);
  }

  /* 2. Weighted Hessian-vector product adjoint duality: <u, H(w, v)> == <w, D^2 p[u, v]> */
  for (size_t r = 0u; r < dim; ++r) {
    w_desc[r] = sin(0.37 * (double)(r + 1u));
  }
  check_ok(
      rgdesc_weighted_hessian_vec(plan, &sys, w_desc, dim, v, n_dof, hwv, n_dof),
      "weighted_hessian_vec");
  double dual_lhs = 0.0;
  double dual_rhs = 0.0;
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(isfinite(hwv[i]), "hwv finite", label);
    dual_lhs += u[i] * hwv[i];
  }
  for (size_t r = 0u; r < dim; ++r) {
    dual_rhs += w_desc[r] * d2_uv[r];
  }
  require_cond(
      fabs(dual_lhs - dual_rhs) <= tol_dual * (1.0 + fabs(dual_lhs)),
      "weighted_hessian_vec adjoint duality",
      label);

  /* 3. PullbackMetric with parameter-free OAS (damping == 0.0) & translation removal */
  rgdesc_status_t metric_st = RGDESC_ERR_NULL;
  rgdesc_pullback_metric_t *metric = rgdesc_pullback_metric_create(
      plan, &sys, NULL, 0u, NULL, 0u, 1u, 0.0, &metric_st);
  check_ok(metric_st, "pullback_metric_create (OAS)");
  require_cond(metric != NULL, "metric != NULL", label);

  double eff_lam = rgdesc_pullback_metric_eff_damping(metric);
  double oas_rho = rgdesc_pullback_metric_oas_rho(metric);
  double tr_g = rgdesc_pullback_metric_trace_gram(metric);
  require_cond(isfinite(eff_lam) && eff_lam > 0.0, "eff_damping > 0", label);
  require_cond(isfinite(oas_rho) && oas_rho > 0.0 && oas_rho <= 1.0, "oas_rho in (0, 1]", label);
  require_cond(isfinite(tr_g) && tr_g > 0.0, "trace_gram > 0", label);
  require_cond(rgdesc_pullback_metric_free_dim(metric) == n_dof - 3u, "free_dim", label);
  require_cond(rgdesc_pullback_metric_n_dof(metric) == n_dof, "n_dof", label);

  /* Inner product & norm */
  double ip_vv = 0.0;
  double norm_v = 0.0;
  check_ok(rgdesc_pullback_metric_inner(metric, v, v, n_dof, &ip_vv), "metric_inner(v, v)");
  check_ok(rgdesc_pullback_metric_norm(metric, v, n_dof, &norm_v), "metric_norm(v)");
  require_cond(
      fabs(norm_v * norm_v - ip_vv) <= tol_dual * (1.0 + ip_vv),
      "norm^2 == inner",
      label);

  /* Riemannian gradient duality: <u, g_R>_G == <u, g>_2 */
  check_ok(
      rgdesc_pullback_metric_riemannian_gradient(metric, euc_grad, n_dof, rgrad),
      "riemannian_gradient");
  double ip_u_rgrad = 0.0;
  check_ok(
      rgdesc_pullback_metric_inner(metric, u, rgrad, n_dof, &ip_u_rgrad),
      "metric_inner(u, rgrad)");
  double euc_ip = 0.0;
  for (size_t i = 0u; i < n_dof; ++i) {
    euc_ip += u[i] * euc_grad[i];
  }
  require_cond(
      fabs(ip_u_rgrad - euc_ip) <= tol_solve * (1.0 + fabs(euc_ip)),
      "riemannian_gradient duality",
      label);

  /* Christoffel symmetry & horizontal translation invariance */
  check_ok(
      rgdesc_pullback_metric_christoffel(metric, plan, &sys, u, v, n_dof, gamma_uv),
      "christoffel(u, v)");
  check_ok(
      rgdesc_pullback_metric_christoffel(metric, plan, &sys, v, u, n_dof, gamma_vu),
      "christoffel(v, u)");
  check_ok(
      rgdesc_pullback_metric_christoffel(metric, plan, &sys, v, v, n_dof, gamma_vv),
      "christoffel(v, v)");
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(isfinite(gamma_uv[i]), "gamma_uv finite", label);
    require_cond(
        fabs(gamma_uv[i] - gamma_vu[i]) <= tol_dual * (1.0 + fabs(gamma_uv[i])),
        "christoffel symmetry",
        label);
  }
  for (size_t ax = 0u; ax < 3u; ++ax) {
    double net_t = 0.0;
    for (size_t a = 0u; a < n_atoms; ++a) {
      net_t += gamma_uv[3u * a + ax];
    }
    require_cond(fabs(net_t) <= tol_solve, "christoffel zero translation", label);
  }

  /* Geodesic retraction & normal curvature parity (including NULL optional pointers) */
  double kappa_retr = -1.0;
  double accel_retr = -1.0;
  check_ok(
      rgdesc_pullback_metric_geodesic_retract(
          metric, plan, &sys, v, n_dof, step_retr, &kappa_retr, &accel_retr),
      "geodesic_retract");
  check_ok(
      rgdesc_pullback_metric_geodesic_retract(
          metric, plan, &sys, v, n_dof, step_null_opt, NULL, NULL),
      "geodesic_retract (NULL opts)");
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(isfinite(step_retr[i]), "step_retr finite", label);
    require_cond(
        fabs(step_retr[i] - (v[i] - 0.5 * gamma_vv[i])) <= tol_dual * (1.0 + fabs(v[i])),
        "geodesic_retract step",
        label);
    require_cond(
        fabs(step_retr[i] - step_null_opt[i]) <= tol_dual * (1.0 + fabs(step_retr[i])),
        "geodesic_retract NULL opts parity",
        label);
  }

  double kappa_nc = -1.0;
  double radius_nc = -1.0;
  double accel_nc = -1.0;
  check_ok(
      rgdesc_pullback_metric_normal_curvature(
          metric, plan, &sys, v, n_dof, &kappa_nc, &radius_nc, &accel_nc),
      "normal_curvature");
  require_cond(isfinite(kappa_nc) && kappa_nc >= 0.0, "kappa_nc >= 0", label);
  require_cond(
      fabs(kappa_retr - kappa_nc) <= tol_dual * (1.0 + fabs(kappa_nc)),
      "kappa_retr == kappa_nc",
      label);
  require_cond(
      fabs(accel_retr - accel_nc) <= tol_dual * (1.0 + fabs(accel_nc)),
      "accel_retr == accel_nc",
      label);
  if (kappa_nc > eps) {
    require_cond(
        fabs(radius_nc - 1.0 / kappa_nc) <= tol_dual * (1.0 + fabs(radius_nc)),
        "radius_nc == 1 / kappa_nc",
        label);
  }
  check_ok(
      rgdesc_pullback_metric_normal_curvature(
          metric, plan, &sys, v, n_dof, NULL, NULL, NULL),
      "normal_curvature (NULL opts)");

  /* Parallel transport: w_H - Gamma[v_H, w_H] */
  check_ok(
      rgdesc_pullback_metric_christoffel(metric, plan, &sys, v, w_tan, n_dof, gamma_vw),
      "christoffel(v, w)");
  check_ok(
      rgdesc_pullback_metric_parallel_transport(metric, plan, &sys, v, w_tan, n_dof, pt_vec),
      "parallel_transport");
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(isfinite(pt_vec[i]), "pt_vec finite", label);
    require_cond(
        fabs(pt_vec[i] - (w_tan[i] - gamma_vw[i])) <= tol_dual * (1.0 + fabs(w_tan[i])),
        "parallel_transport formula",
        label);
  }

  /* Riemannian HVP self-adjointness: <u, Hess_G E[v]>_G == <v, Hess_G E[u]>_G */
  apply_sym_hess_c(u, hu, n_dof);
  apply_sym_hess_c(v, hv, n_dof);
  check_ok(
      rgdesc_pullback_metric_riemannian_hvp(
          metric, plan, &sys, euc_grad, hu, u, n_dof, rhvp_u),
      "riemannian_hvp(u)");
  check_ok(
      rgdesc_pullback_metric_riemannian_hvp(
          metric, plan, &sys, euc_grad, hv, v, n_dof, rhvp_v),
      "riemannian_hvp(v)");
  double sym_lhs = 0.0;
  double sym_rhs = 0.0;
  check_ok(
      rgdesc_pullback_metric_inner(metric, u, rhvp_v, n_dof, &sym_lhs),
      "inner(u, rhvp_v)");
  check_ok(
      rgdesc_pullback_metric_inner(metric, v, rhvp_u, n_dof, &sym_rhs),
      "inner(v, rhvp_u)");
  require_cond(
      fabs(sym_lhs - sym_rhs) <= tol_solve * (1.0 + fabs(sym_lhs)),
      "riemannian_hvp self-adjointness",
      label);

  /* Sectional curvature: K = R / area_sq, 2-plane invariance, collinear rejection */
  double k1 = 0.0;
  double r1 = 0.0;
  double a1 = 0.0;
  check_ok(
      rgdesc_pullback_metric_sectional_curvature(
          metric, plan, &sys, u, v, n_dof, &k1, &r1, &a1),
      "sectional_curvature(u, v)");
  require_cond(isfinite(k1) && isfinite(r1) && isfinite(a1) && a1 > 0.0, "sectional finite", label);
  require_cond(fabs(k1 - r1 / a1) <= tol_dual * (1.0 + fabs(k1)), "K == R / area_sq", label);

  for (size_t i = 0u; i < n_dof; ++i) {
    u2[i] = u[i] + 0.6 * v[i];
    v2[i] = -0.4 * u[i] + 1.3 * v[i];
  }
  double k2 = 0.0;
  check_ok(
      rgdesc_pullback_metric_sectional_curvature(
          metric, plan, &sys, u2, v2, n_dof, &k2, NULL, NULL),
      "sectional_curvature(u2, v2)");
  require_cond(
      fabs(k1 - k2) <= tol_solve * (1.0 + fabs(k1)),
      "sectional 2-plane invariance",
      label);

  require_cond(
      rgdesc_pullback_metric_sectional_curvature(
          metric, plan, &sys, u, u, n_dof, &k2, NULL, NULL) == RGDESC_ERR_INVALID_GEOMETRY,
      "collinear sectional error",
      label);

  /* Curvature-adaptive geodesic retraction: unclipped, clipped, zero, and NULL opts */
  for (size_t i = 0u; i < n_dof; ++i) {
    v_zero[i] = 0.0;
    u_twice[i] = 2.0 * u[i];
  }
  double step_scale = 0.0;
  uint8_t clipped_u8 = 1u;
  double kappa_adap = -1.0;
  double radius_adap = -1.0;

  const rgdesc_pullback_metric_t *adap_metric = metric;
  rgdesc_pullback_metric_t *metric_curv = NULL;
  double *gamma_vv_curv = NULL;
  const double *adap_gamma_vv = gamma_vv;
  double adap_norm_v = norm_v;
  double adap_kappa_nc = kappa_nc;
  double adap_accel_nc = accel_nc;
  double rate = fmax(kappa_nc * norm_v, 0.5 * accel_nc);

  /* When OAS saturates at rho == 1 (n_samples < k_free on small free clusters),
   * G_OAS = mean_diag * I_k is flat Euclidean space: verify flat invariants on
   * the OAS metric, then verify curvature clipping on fixed damping = 0.25. */
  if (oas_rho >= 1.0 - tol_dual) {
    require_cond(rate <= tol_solve, "flat OAS curvature rate == 0", label);
    check_ok(
        rgdesc_pullback_metric_curvature_adaptive_retract(
            metric, plan, &sys, v, n_dof, step_adap, &step_scale, &clipped_u8,
            &kappa_adap, &radius_adap),
        "curvature_adaptive_retract (flat OAS)");
    require_cond(fabs(step_scale - 1.0) <= tol_dual, "flat OAS step_scale == 1", label);
    require_cond(clipped_u8 == 0u, "flat OAS unclipped", label);
    require_cond(
        fabs(kappa_adap) <= tol_solve && isinf(radius_adap) && radius_adap > 0.0,
        "flat OAS zero curvature and +Inf radius",
        label);
    for (size_t i = 0u; i < n_dof; ++i) {
      require_cond(
          fabs(step_adap[i] - v[i]) <= tol_solve * (1.0 + fabs(v[i])),
          "flat OAS step == v",
          label);
    }

    metric_curv = rgdesc_pullback_metric_create(
        plan, &sys, NULL, 0u, NULL, 0u, 1u, 0.25, &metric_st);
    check_ok(metric_st, "pullback_metric_create (curved fixed damping)");
    require_cond(metric_curv != NULL, "metric_curv != NULL", label);
    gamma_vv_curv = (double *)calloc(n_dof, sizeof(double));
    assert(gamma_vv_curv != NULL);
    check_ok(
        rgdesc_pullback_metric_norm(metric_curv, v, n_dof, &adap_norm_v),
        "metric_curv norm(v)");
    check_ok(
        rgdesc_pullback_metric_normal_curvature(
            metric_curv, plan, &sys, v, n_dof, &adap_kappa_nc, NULL, &adap_accel_nc),
        "metric_curv normal_curvature(v)");
    check_ok(
        rgdesc_pullback_metric_christoffel(
            metric_curv, plan, &sys, v, v, n_dof, gamma_vv_curv),
        "metric_curv christoffel(v, v)");
    adap_metric = metric_curv;
    adap_gamma_vv = gamma_vv_curv;
    rate = fmax(adap_kappa_nc * adap_norm_v, 0.5 * adap_accel_nc);
  }

  require_cond(rate > eps, "curvature rate > eps", label);
  const double s_small = 0.25 / (1.0 + rate);
  const double s_large = 4.0 / rate;
  for (size_t i = 0u; i < n_dof; ++i) {
    v_small[i] = s_small * v[i];
    v_large[i] = s_large * v[i];
  }

  check_ok(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          adap_metric, plan, &sys, v_small, n_dof, step_adap, &step_scale, &clipped_u8,
          &kappa_adap, &radius_adap),
      "curvature_adaptive_retract (small)");
  require_cond(fabs(step_scale - 1.0) <= tol_dual, "small step_scale == 1", label);
  require_cond(clipped_u8 == 0u, "small unclipped", label);
  require_cond(
      fabs(kappa_adap - adap_kappa_nc) <= tol_dual * (1.0 + adap_kappa_nc),
      "small kappa_adap == kappa_nc",
      label);
  for (size_t i = 0u; i < n_dof; ++i) {
    const double lin = s_small * v[i];
    const double quad = 0.5 * s_small * s_small * adap_gamma_vv[i];
    const double expected = lin - quad;
    require_cond(
        fabs(step_adap[i] - expected) <= tol_solve * (1.0 + fabs(lin) + fabs(quad)),
        "small adaptive step formula",
        label);
  }

  check_ok(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          adap_metric, plan, &sys, v_large, n_dof, step_adap, &step_scale, &clipped_u8,
          &kappa_adap, &radius_adap),
      "curvature_adaptive_retract (large)");
  require_cond(clipped_u8 == 1u, "large clipped", label);
  require_cond(step_scale > 0.0 && step_scale < 1.0, "large step_scale in (0, 1)", label);
  require_cond(fabs(step_scale - 0.25) <= tol_solve, "large step_scale == 0.25", label);
  const double eff_scale = step_scale * s_large;
  require_cond(
      kappa_adap * eff_scale * adap_norm_v <= 1.0 + tol_solve,
      "large normal deflection <= 1",
      label);
  if (kappa_adap > eps) {
    require_cond(
        fabs(radius_adap - 1.0 / kappa_adap) <= tol_dual * (1.0 + fabs(radius_adap)),
        "adaptive curvature_radius == 1 / kappa",
        label);
  }
  for (size_t i = 0u; i < n_dof; ++i) {
    const double lin = eff_scale * v[i];
    const double quad = 0.5 * eff_scale * eff_scale * adap_gamma_vv[i];
    const double expected = lin - quad;
    require_cond(
        fabs(step_adap[i] - expected) <= tol_solve * (1.0 + fabs(lin) + fabs(quad)),
        "large adaptive step formula",
        label);
  }

  check_ok(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          adap_metric, plan, &sys, v_large, n_dof, step_adap_null, NULL, NULL, NULL, NULL),
      "curvature_adaptive_retract (NULL opts)");
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(
        fabs(step_adap[i] - step_adap_null[i]) <= tol_dual * (1.0 + fabs(step_adap[i])),
        "adaptive NULL opts parity",
        label);
  }

  check_ok(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          adap_metric, plan, &sys, v_zero, n_dof, step_adap, &step_scale, &clipped_u8,
          &kappa_adap, &radius_adap),
      "curvature_adaptive_retract (zero)");
  require_cond(fabs(step_scale - 1.0) <= tol_dual && clipped_u8 == 0u, "zero unclipped", label);
  require_cond(fabs(kappa_adap) <= tol_dual && isinf(radius_adap) && radius_adap > 0.0,
      "zero flat radius inf", label);
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(fabs(step_adap[i]) <= tol_dual, "zero adaptive step == 0", label);
  }
  free(gamma_vv_curv);
  rgdesc_pullback_metric_free(metric_curv);

  /* Intrinsic Ricci curvature: ratio, quadratic scaling, zero tangent, NULL opts */
  double ip_uu = 0.0;
  check_ok(rgdesc_pullback_metric_inner(metric, u, u, n_dof, &ip_uu), "metric_inner(u, u)");
  require_cond(ip_uu > 0.0, "ip_uu > 0", label);
  double ric_uu = 0.0;
  double norm_ric = 0.0;
  double h_norm_ric = 0.0;
  check_ok(
      rgdesc_pullback_metric_ricci_curvature(
          metric, plan, &sys, u, n_dof, &ric_uu, &norm_ric, &h_norm_ric),
      "ricci_curvature(u)");
  require_cond(
      isfinite(ric_uu) && isfinite(norm_ric) && isfinite(h_norm_ric) && h_norm_ric >= 0.0,
      "ricci finite",
      label);
  require_cond(
      fabs(norm_ric - ric_uu / ip_uu) <= tol_solve * (1.0 + fabs(norm_ric)),
      "normalized_ricci == ricci_uu / ||u||_G^2",
      label);

  double ric_2u = 0.0;
  double norm_ric_2u = 0.0;
  check_ok(
      rgdesc_pullback_metric_ricci_curvature(
          metric, plan, &sys, u_twice, n_dof, &ric_2u, &norm_ric_2u, NULL),
      "ricci_curvature(2u)");
  require_cond(
      fabs(ric_2u - 4.0 * ric_uu) <= tol_solve * (1.0 + fabs(ric_2u)),
      "ricci quadratic scaling",
      label);
  require_cond(
      fabs(norm_ric_2u - norm_ric) <= tol_solve * (1.0 + fabs(norm_ric)),
      "normalized_ricci scale invariance",
      label);

  double ric_zero = 1.0;
  double norm_ric_zero = 1.0;
  check_ok(
      rgdesc_pullback_metric_ricci_curvature(
          metric, plan, &sys, v_zero, n_dof, &ric_zero, &norm_ric_zero, NULL),
      "ricci_curvature(0)");
  require_cond(fabs(ric_zero) <= tol_dual && fabs(norm_ric_zero) <= tol_dual, "ricci(0) == 0", label);
  check_ok(
      rgdesc_pullback_metric_ricci_curvature(
          metric, plan, &sys, u, n_dof, NULL, NULL, NULL),
      "ricci_curvature (NULL opts)");

  /* Intrinsic scalar curvature: Gauss identity, mean curvature parity, mean K, NULL opts */
  double scal_s = 0.0;
  double h_norm_sc = 0.0;
  double frob_sq = 0.0;
  double mean_k = 0.0;
  check_ok(
      rgdesc_pullback_metric_scalar_curvature(
          metric, plan, &sys, &scal_s, &h_norm_sc, &frob_sq, &mean_k),
      "scalar_curvature");
  require_cond(
      isfinite(scal_s) && isfinite(h_norm_sc) && h_norm_sc >= 0.0 &&
          isfinite(frob_sq) && frob_sq >= 0.0 && isfinite(mean_k),
      "scalar_curvature finite",
      label);
  require_cond(
      fabs(h_norm_ric - h_norm_sc) <= tol_solve * (1.0 + h_norm_sc),
      "ricci/scalar mean_curvature_norm parity",
      label);
  require_cond(
      fabs((h_norm_sc * h_norm_sc - frob_sq) - scal_s) <=
          tol_solve * (1.0 + fabs(scal_s) + frob_sq),
      "Gauss scalar curvature identity",
      label);
  const size_t k_free = rgdesc_pullback_metric_free_dim(metric);
  require_cond(k_free >= 2u, "k_free >= 2", label);
  const double expected_mean_k = scal_s / (double)(k_free * (k_free - 1u));
  require_cond(
      fabs(mean_k - expected_mean_k) <= tol_dual * (1.0 + fabs(mean_k)),
      "mean_sectional_curvature == S / (k*(k-1))",
      label);
  check_ok(
      rgdesc_pullback_metric_scalar_curvature(metric, plan, &sys, NULL, NULL, NULL, NULL),
      "scalar_curvature (NULL opts)");

  /* Error-path checks for the 3 new curvature/retraction entry points */
  require_cond(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          metric, plan, &sys, v, n_dof - 1u, step_adap, NULL, NULL, NULL, NULL) ==
          RGDESC_ERR_DIM_MISMATCH,
      "adaptive retract dim mismatch",
      label);
  require_cond(
      rgdesc_pullback_metric_curvature_adaptive_retract(
          metric, plan, &sys, v, n_dof, NULL, NULL, NULL, NULL, NULL) == RGDESC_ERR_NULL,
      "adaptive retract NULL step_out",
      label);
  require_cond(
      rgdesc_pullback_metric_ricci_curvature(
          metric, plan, &sys, u, n_dof - 1u, NULL, NULL, NULL) == RGDESC_ERR_DIM_MISMATCH,
      "ricci dim mismatch",
      label);
  require_cond(
      rgdesc_pullback_metric_scalar_curvature(NULL, plan, &sys, NULL, NULL, NULL, NULL) ==
          RGDESC_ERR_NULL,
      "scalar NULL metric",
      label);

  /* 4. Explicit damping, custom weights, and frozen coordinate */
  for (size_t r = 0u; r < dim; ++r) {
    custom_w[r] = 1.5;
  }
  frozen[2] = 1u;
  rgdesc_pullback_metric_t *metric_fixed = rgdesc_pullback_metric_create(
      plan, &sys, custom_w, dim, frozen, n_dof, 0u, 0.25, &metric_st);
  check_ok(metric_st, "pullback_metric_create (fixed)");
  require_cond(metric_fixed != NULL, "metric_fixed != NULL", label);
  require_cond(
      fabs(rgdesc_pullback_metric_eff_damping(metric_fixed) - 0.25) <= tol_dual,
      "fixed eff_damping",
      label);
  require_cond(isnan(rgdesc_pullback_metric_oas_rho(metric_fixed)), "fixed oas_rho NaN", label);
  require_cond(
      rgdesc_pullback_metric_free_dim(metric_fixed) == n_dof - 1u,
      "fixed free_dim",
      label);
  check_ok(
      rgdesc_pullback_metric_christoffel(metric_fixed, plan, &sys, u, v, n_dof, gamma_f),
      "christoffel (fixed)");
  require_cond(
      isfinite(gamma_f[2]) && fabs(gamma_f[2]) <= 0.0,
      "frozen coordinate zeroed",
      label);

  rgdesc_pullback_metric_free(metric_fixed);
  rgdesc_pullback_metric_free(metric);
  free(step_adap_null);
  free(step_adap);
  free(u_twice);
  free(v_zero);
  free(v_large);
  free(v_small);
  free(gamma_f);
  free(frozen);
  free(custom_w);
  free(rhvp_v);
  free(rhvp_u);
  free(hv);
  free(hu);
  free(pt_vec);
  free(step_null_opt);
  free(step_retr);
  free(gamma_vw);
  free(gamma_vv);
  free(gamma_vu);
  free(gamma_uv);
  free(rgrad);
  free(euc_grad);
  free(hwv);
  free(w_desc);
  free(jvp_m);
  free(jvp_p);
  free(pos_m);
  free(pos_p);
  free(d2_vu);
  free(d2_uv);
  free(v2);
  free(u2);
  free(w_raw);
  free(v_raw);
  free(u_raw);
  free(w_tan);
  free(v);
  free(u);
}

static void test_second_order_and_pullback_metric(void) {
  /* Null-handle safety */
  require_cond(rgdesc_supports_second_order(NULL) == 0, "null supports_second_order", "null");
  require_cond(rgdesc_pullback_metric_eff_damping(NULL) == 0.0, "null eff_damping", "null");
  require_cond(isnan(rgdesc_pullback_metric_oas_rho(NULL)), "null oas_rho", "null");
  require_cond(rgdesc_pullback_metric_trace_gram(NULL) == 0.0, "null trace_gram", "null");
  require_cond(rgdesc_pullback_metric_free_dim(NULL) == 0u, "null free_dim", "null");
  require_cond(rgdesc_pullback_metric_n_dof(NULL) == 0u, "null n_dof", "null");
  rgdesc_pullback_metric_free(NULL);

  const double pos[12] = {
      0.0, 0.0, 0.0,
      1.35, 0.12, -0.08,
      -0.45, 1.38, 0.31,
      0.28, -0.52, 1.44,
  };
  const uint32_t species[4] = {6u, 7u, 1u, 1u};
  const uint32_t vocab[3] = {1u, 6u, 7u};

  /* SOAP */
  rgdesc_soap_config_t soap_cfg = rgdesc_soap_config_default();
  soap_cfg.cutoff = 4.0;
  soap_cfg.smoothing_width = 0.5;
  soap_cfg.gaussian_width = 0.35;
  soap_cfg.max_radial = 3u;
  soap_cfg.max_angular = 2u;
  soap_cfg.normalization = RGDESC_NORM_NONE;
  soap_cfg.species_vocab = vocab;
  soap_cfg.n_species = 3u;
  rgdesc_plan_t *soap_plan = NULL;
  check_ok(rgdesc_plan_create_soap(&soap_cfg, &soap_plan), "create_soap (2nd order)");
  verify_second_order_and_metric(soap_plan, pos, 4u, species, "soap");
  rgdesc_plan_destroy(soap_plan);

  /* ACE */
  rgdesc_ace_config_t ace_cfg = rgdesc_ace_config_default();
  ace_cfg.cutoff = 4.0;
  ace_cfg.smoothing_width = 0.5;
  ace_cfg.gaussian_width = 0.35;
  ace_cfg.max_radial = 3u;
  ace_cfg.max_angular = 2u;
  ace_cfg.radial_basis = RGDESC_RADIAL_CHEBYSHEV;
  ace_cfg.normalization = RGDESC_NORM_NONE;
  ace_cfg.species_vocab = vocab;
  ace_cfg.n_species = 3u;
  rgdesc_plan_t *ace_plan = NULL;
  check_ok(rgdesc_plan_create_ace(&ace_cfg, &ace_plan), "create_ace (2nd order)");
  verify_second_order_and_metric(ace_plan, pos, 4u, species, "ace");
  rgdesc_plan_destroy(ace_plan);

  /* Morse */
  rgdesc_pair_config_t pair_cfg = rgdesc_pair_config_default();
  rgdesc_plan_t *morse_plan = NULL;
  check_ok(rgdesc_plan_create_morse(&pair_cfg, &morse_plan), "create_morse (2nd order)");
  verify_second_order_and_metric(morse_plan, pos, 4u, NULL, "morse");

  /* Error-path validation (dim mismatch and invalid negative damping) */
  rgdesc_system_t sys = rgdesc_system_default();
  sys.n_atoms = 4u;
  sys.positions = pos;
  double dummy_v[12] = {0.0};
  double dummy_hvp[12] = {0.0};
  double dummy_out[6] = {0.0};
  require_cond(
      rgdesc_directional_second_derivative(
          morse_plan, &sys, dummy_v, dummy_v, 11u, dummy_out, 6u) == RGDESC_ERR_DIM_MISMATCH,
      "d2 dim mismatch rejects cleanly",
      "morse");
  require_cond(
      rgdesc_weighted_hessian_vec(
          morse_plan, &sys, dummy_out, 5u, dummy_v, 12u, dummy_hvp, 12u) == RGDESC_ERR_DIM_MISMATCH,
      "weighted_hessian_vec dim mismatch rejects cleanly",
      "morse");
  rgdesc_status_t bad_st = RGDESC_OK;
  rgdesc_pullback_metric_t *bad_metric = rgdesc_pullback_metric_create(
      morse_plan, &sys, NULL, 0u, NULL, 0u, 1u, -1.0, &bad_st);
  require_cond(
      bad_metric == NULL && bad_st == RGDESC_ERR_INVALID_CONFIG,
      "negative damping rejected",
      "morse");
  rgdesc_plan_destroy(morse_plan);

  /* InvDist */
  rgdesc_plan_t *inv_plan = NULL;
  check_ok(rgdesc_plan_create_invdist(&pair_cfg, &inv_plan), "create_invdist (2nd order)");
  verify_second_order_and_metric(inv_plan, pos, 4u, NULL, "invdist");
  rgdesc_plan_destroy(inv_plan);

  /* Steinhardt (smooth C2 q_l and Lechner-Dellago averaged qbar_l) */
  const uint32_t l_vals[2] = {4u, 6u};
  rgdesc_steinhardt_config_t st_cfg = rgdesc_steinhardt_config_default();
  st_cfg.cutoff = 2.8;
  st_cfg.smoothing_kind = RGDESC_SMOOTHING_POLYNOMIAL_C2;
  st_cfg.smoothing_width = 1.0;
  st_cfg.aggregation = RGDESC_AGG_PER_ATOM;
  st_cfg.l_values = l_vals;
  st_cfg.n_l_values = 2u;
  st_cfg.averaged_qbar = 0u;
  rgdesc_plan_t *st_ql = NULL;
  check_ok(rgdesc_plan_create_steinhardt(&st_cfg, &st_ql), "create_steinhardt ql (2nd order)");
  verify_second_order_and_metric(st_ql, pos, 4u, NULL, "steinhardt_ql");
  rgdesc_plan_destroy(st_ql);

  st_cfg.averaged_qbar = 1u;
  rgdesc_plan_t *st_qbar = NULL;
  check_ok(rgdesc_plan_create_steinhardt(&st_cfg, &st_qbar), "create_steinhardt qbar (2nd order)");
  verify_second_order_and_metric(st_qbar, pos, 4u, NULL, "steinhardt_qbar");
  rgdesc_plan_destroy(st_qbar);
}

static void test_structure(void) {
  /* A hexagonal close-packed crystal with the nearest distance 1 and two atoms in its cell. */
  const double pos[6] = {0.0, 0.0, 0.0, 0.0, sqrt(1.0 / 3.0), sqrt(2.0 / 3.0)};
  const double cell[9] = {
      1.0, 0.0, 0.0,
      -0.5, sqrt(0.75), 0.0,
      0.0, 0.0, sqrt(8.0 / 3.0),
  };
  rgdesc_system_t crystal = rgdesc_system_default();
  crystal.n_atoms = 2u;
  crystal.positions = pos;
  crystal.cell_kind = RGDESC_CELL_TRICLINIC;
  memcpy(crystal.cell, cell, sizeof cell);
  memset(crystal.periodic, 1, sizeof crystal.periodic);

  rgdesc_cna_t *results[2] = {NULL, NULL};
  check_ok(rgdesc_structure_cna(&crystal, 1.2, &results[0]), "structure_cna");
  check_ok(rgdesc_structure_adaptive_cna(&crystal, &results[1]), "structure_adaptive_cna");
  const double cutoffs[2] = {1.2, 0.5 * (1.0 + sqrt(2.0))};
  for (size_t m = 0; m < 2u; ++m) {
    const rgdesc_cna_t *cna = results[m];
    require_cond(cna->version.major == RGDESC_ABI_MAJOR, "version", "structure");
    require_cond(cna->n_atoms == 2u && cna->n_bonds == 24u, "number of bonds", "structure");
    require_cond(cna->offsets[0] == 0u, "first offset", "structure");
    for (size_t i = 0; i < 2u; ++i) {
      require_cond(cna->classes[i] == RGDESC_STRUCTURE_HCP, "class", "structure");
      require_cond(fabs(cna->cutoffs[i] - cutoffs[m]) < 1e-12, "cutoff", "structure");
      require_cond(cna->offsets[i + 1u] == 12u * (i + 1u), "offset", "structure");
      size_t in_line = 0u;
      for (size_t b = cna->offsets[i]; b < cna->offsets[i + 1u]; ++b) {
        double squared = 0.0;
        for (size_t xyz = 0; xyz < 3u; ++xyz) {
          double r = pos[3u * cna->neighbors[b] + xyz] - pos[3u * i + xyz];
          for (size_t k = 0; k < 3u; ++k) {
            r += cna->shifts[3u * b + k] * cell[3u * k + xyz];
          }
          squared += r * r;
        }
        require_cond(fabs(squared - 1.0) < 1e-12, "length of a bond", "structure");
        const uint8_t *signature = cna->signatures + 3u * b;
        require_cond(signature[0] == 4u && signature[1] == 2u, "signature", "structure");
        require_cond(signature[2] == 1u || signature[2] == 2u, "longest chain", "structure");
        in_line += signature[2] == 1u;
      }
      require_cond(in_line == 6u, "six bonds of each kind", "structure");
    }
    rgdesc_cna_free(results[m]);
  }
  rgdesc_cna_free(NULL);
  require_cond(
      rgdesc_structure_cna(&crystal, -1.0, &results[0]) == RGDESC_ERR_INVALID_CONFIG &&
          results[0] == NULL,
      "NULL after an error",
      "structure");

  /* The neighbours of the two atoms are turned by 60 degrees about z against each other. */
  uint32_t classes[2];
  double rmsd[2];
  double quaternions[8];
  double nearest[2];
  check_ok(
      rgdesc_structure_ptm(&crystal, 0.1, classes, rmsd, quaternions, nearest), "structure_ptm");
  for (size_t i = 0; i < 2u; ++i) {
    const double *q = quaternions + 4u * i;
    require_cond(classes[i] == RGDESC_STRUCTURE_HCP, "class of the template", "structure");
    require_cond(rmsd[i] < 1e-12, "deviation", "structure");
    require_cond(fabs(nearest[i] - 1.0) < 1e-12, "nearest distance", "structure");
    require_cond(fabs(q[1]) < 1e-12 && fabs(q[2]) < 1e-12, "axis", "structure");
    require_cond(fabs(q[0] * q[0] + q[3] * q[3] - 1.0) < 1e-12, "unit quaternion", "structure");
  }
  require_cond(
      fabs(quaternions[0] + quaternions[4] - 1.0 - sqrt(0.75)) < 1e-12, "angles", "structure");

  /* Two triangles share an edge, and a square is far away from them. */
  const double planar[24] = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.8, 0.0, -0.5, 0.8, 0.0,
      9.0, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 1.0, 0.0, 9.0, 1.0, 0.0,
  };
  const size_t expected_counts[3] = {2u, 1u, 0u};
  const uint32_t expected_atoms[24] = {
      2u, 0u, 0u, 1u, 0u, 0u, 2u, 0u, 0u, 1u, 0u, 0u,
      0u, 1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u,
  };
  rgdesc_system_t cluster = rgdesc_system_default();
  cluster.n_atoms = 8u;
  cluster.positions = planar;
  size_t counts[3];
  uint32_t atoms[24];
  check_ok(rgdesc_structure_rings(&cluster, 1.2, counts, atoms), "structure_rings");
  require_cond(memcmp(counts, expected_counts, sizeof counts) == 0, "rings", "structure");
  require_cond(memcmp(atoms, expected_atoms, sizeof atoms) == 0, "rings of an atom", "structure");
  require_cond(
      rgdesc_structure_rings(&crystal, 1.2, counts, NULL) == RGDESC_ERR_INVALID_CONFIG,
      "rings of a crystal",
      "structure");
}


static void fill_cloud(rgdesc_align_cloud_t *cloud, const double *positions, size_t n_atoms) {
  *cloud = (rgdesc_align_cloud_t){0};
  cloud->version.major = RGDESC_ABI_MAJOR;
  cloud->version.minor = RGDESC_ABI_MINOR;
  cloud->n_atoms = n_atoms;
  cloud->positions = positions;
}

static void test_align(void) {
  rgdesc_align_fit_t fit = {0};
  require_cond(rgdesc_align_fit(NULL, NULL, NULL, &fit) == RGDESC_ERR_NULL, "null cloud", "align");
  require_cond(rgdesc_align_fit(NULL, NULL, NULL, NULL) == RGDESC_ERR_NULL, "null result", "align");

  const double reference[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  const double mobile[] = {1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0};
  rgdesc_align_cloud_t ref_cloud, mob_cloud;
  fill_cloud(&ref_cloud, reference, 3);
  fill_cloud(&mob_cloud, mobile, 3);
  check_ok(rgdesc_align_fit(&ref_cloud, &mob_cloud, NULL, &fit), "translated triangle");
  require_cond(fit.rmsd < 1e-8, "rmsd of a translation", "align");
  require_cond(fit.reflected == 0, "proper map", "align");

  double placed[9];
  check_ok(rgdesc_align_apply(&fit, mobile, 3, placed), "apply");
  double miss = 0.0;
  for (int i = 0; i < 9; i++) {
    double d = placed[i] - reference[i];
    miss += d * d;
  }
  require_cond(miss < 1e-12, "placed triangle", "align");

  double rmsd = -1.0;
  check_ok(rgdesc_align_rmsd(&ref_cloud, &mob_cloud, NULL, 0, &rmsd), "aligned rmsd");
  require_cond(rmsd < 1e-8, "aligned rmsd value", "align");

  require_cond(rgdesc_align_apply(NULL, NULL, 0, NULL) == RGDESC_ERR_NULL, "null fit", "align");
  check_ok(rgdesc_align_apply(&fit, NULL, 0, NULL), "empty apply");
  require_cond(
      rgdesc_align_apply(&fit, mobile, 3, NULL) == RGDESC_ERR_NULL, "null placed buffer", "align");
  rgdesc_align_fit_t blank = {0};
  require_cond(
      rgdesc_align_apply(&blank, NULL, 0, NULL) == RGDESC_ERR_ABI_MISMATCH,
      "empty apply checks the fit",
      "align");

  check_ok(rgdesc_align_fit_batch(&ref_cloud, NULL, 0, NULL, NULL), "empty batch");
  rgdesc_align_fit_config_t bad_solver = rgdesc_align_fit_config_default();
  bad_solver.solver = 9u;
  require_cond(
      rgdesc_align_fit_batch(&ref_cloud, NULL, 0, &bad_solver, NULL) == RGDESC_ERR_INVALID_CONFIG,
      "empty batch checks the config",
      "align");
  require_cond(
      rgdesc_align_fit_batch(&ref_cloud, mobile, 1, NULL, NULL) == RGDESC_ERR_NULL,
      "null batch buffer",
      "align");

  check_ok(rgdesc_align_rmsd_matrix(NULL, 0, 3, NULL, 0, NULL), "empty matrix");
  require_cond(
      rgdesc_align_rmsd_matrix(mobile, 1, 3, NULL, 0, NULL) == RGDESC_ERR_NULL,
      "null matrix buffer",
      "align");

  size_t reference_index[3];
  size_t mobile_index[3];
  double distances[3];
  rgdesc_align_match_out_t matched = {0};
  matched.version.major = RGDESC_ABI_MAJOR;
  matched.version.minor = RGDESC_ABI_MINOR;
  matched.reference_index = reference_index;
  matched.mobile_index = mobile_index;
  matched.distances = distances;
  matched.capacity = 3;
  rgdesc_align_match_config_t stale = rgdesc_align_match_config_default();
  stale.n_anchor_reference = 1;
  stale.anchor_reference = (const size_t *)(uintptr_t)1;
  stale.n_anchor_mobile = 1;
  stale.anchor_mobile = (const size_t *)(uintptr_t)1;
  check_ok(rgdesc_align_match(&ref_cloud, &mob_cloud, &stale, &matched), "stale automatic anchors");
  stale.anchors = 1u;
  check_ok(rgdesc_align_match(&ref_cloud, &mob_cloud, &stale, &matched), "stale centroid anchors");
}

static int names_motion(rgdesc_status_t status) {
  const char *msg = rgdesc_last_error();
  return status == RGDESC_ERR_INVALID_CONFIG && msg != NULL &&
         strstr(msg, "Motion::TranslationOnly") != NULL && strstr(msg, "Motion::Rigid") != NULL &&
         strstr(msg, "Periodic::Rotate") == NULL;
}

static int names_cell(rgdesc_status_t status) {
  const char *msg = rgdesc_last_error();
  return status == RGDESC_ERR_INVALID_CONFIG && msg != NULL &&
         strstr(msg, "Periodic::Translate") != NULL && strstr(msg, "Periodic::Rotate") != NULL &&
         strstr(msg, "Motion::TranslationOnly") == NULL;
}

static rgdesc_align_fit_config_t fit_codes(uint32_t parity, uint32_t motion, uint32_t periodic) {
  rgdesc_align_fit_config_t config = rgdesc_align_fit_config_default();
  config.parity = parity;
  config.motion = motion;
  config.periodic = periodic;
  return config;
}

static void test_align_contract(void) {
  const double reference[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  const double mobile[] = {1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0};
  rgdesc_align_cloud_t ref_cloud, mob_cloud;
  fill_cloud(&ref_cloud, reference, 3);
  fill_cloud(&mob_cloud, mobile, 3);
  size_t reference_index[3];
  size_t mobile_index[3];
  double distances[3];
  rgdesc_align_match_out_t out = {0};
  out.version.major = RGDESC_ABI_MAJOR;
  out.version.minor = RGDESC_ABI_MINOR;
  out.reference_index = reference_index;
  out.mobile_index = mobile_index;
  out.distances = distances;
  out.capacity = 3;

  rgdesc_align_match_config_t zero = {0};
  require_cond(
      rgdesc_align_match(&ref_cloud, &mob_cloud, &zero, &out) == RGDESC_ERR_ABI_MISMATCH,
      "fully zeroed", "align");
  rgdesc_align_match_config_t fields = {0};
  fields.version.major = RGDESC_ABI_MAJOR;
  fields.version.minor = RGDESC_ABI_MINOR;
  require_cond(
      rgdesc_align_match(&ref_cloud, &mob_cloud, &fields, &out) == RGDESC_ERR_ABI_MISMATCH,
      "zeroed fit", "align");
  require_cond(strstr(rgdesc_last_error(), "fit config") != NULL, "fit config named", "align");
  fields.fit.version.major = RGDESC_ABI_MAJOR;
  fields.fit.version.minor = RGDESC_ABI_MINOR;
  require_cond(
      rgdesc_align_match(&ref_cloud, &mob_cloud, &fields, &out) == RGDESC_ERR_INVALID_CONFIG,
      "kmax 0", "align");
  require_cond(strstr(rgdesc_last_error(), "kmax") != NULL, "kmax named", "align");

  const double wide_reference[] = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.1, 0.9, 0.05, 0.05, 1.2, -0.02, 0.4, 0.3, 0.8};
  const double wide_mobile[] = {
      0.6783677743173111, 1.2073696933493099, 0.22467155726103805,
      -0.4102873980120117, 0.8873574637012955, 0.14729377118911524,
      0.4946534568453043, 0.2883989693435811, 0.8843038592731787,
      1.1920530784658396, 0.47158935217354425, 0.19008174349330625,
      0.3657551882367185, -0.1821309794670522, 0.03958406838589143};
  rgdesc_align_cloud_t wide_ref, wide_mob;
  fill_cloud(&wide_ref, wide_reference, 5);
  fill_cloud(&wide_mob, wide_mobile, 5);
  size_t wide_reference_index[5];
  size_t wide_mobile_index[5];
  double wide_distances[5];
  rgdesc_align_match_out_t wide = {0};
  wide.version.major = RGDESC_ABI_MAJOR;
  wide.version.minor = RGDESC_ABI_MINOR;
  wide.reference_index = wide_reference_index;
  wide.mobile_index = wide_mobile_index;
  wide.distances = wide_distances;
  wide.capacity = 5;
  rgdesc_align_match_config_t local = rgdesc_align_match_config_default();
  local.search = 1u;
  check_ok(rgdesc_align_match(&wide_ref, &wide_mob, &local, &wide), "default rounds");
  double with_rounds = wide.fit.rmsd;
  local.rounds = 0u;
  check_ok(rgdesc_align_match(&wide_ref, &wide_mob, &local, &wide), "rounds 0");
  require_cond(wide.fit.rmsd > with_rounds + 0.1, "rounds 0 stays zero", "align");
  local.assignment = 0u;
  check_ok(rgdesc_align_match(&wide_ref, &wide_mob, &local, &wide), "assignment 0");

  const double pair_reference[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  rgdesc_align_cloud_t pair_ref, pair_mob;
  fill_cloud(&pair_ref, pair_reference, 2);
  fill_cloud(&pair_mob, pair_reference, 2);
  rgdesc_align_assign_out_t assigned = {0};
  assigned.version.major = RGDESC_ABI_MAJOR;
  assigned.version.minor = RGDESC_ABI_MINOR;
  assigned.capacity = 0;
  assigned.count = 99;
  assigned.total = -4.0;
  require_cond(
      rgdesc_align_assign(&pair_ref, &pair_mob, NULL, &assigned) == RGDESC_ERR_DIM_MISMATCH,
      "short assignment", "align");
  require_cond(assigned.count == 2, "assignment count", "align");
  require_cond(assigned.total == -4.0, "assignment total", "align");

  rgdesc_align_match_out_t matched = {0};
  matched.version.major = RGDESC_ABI_MAJOR;
  matched.version.minor = RGDESC_ABI_MINOR;
  matched.capacity = 0;
  matched.count = 99;
  matched.fit.rmsd = -3.0;
  require_cond(
      rgdesc_align_match(&ref_cloud, &mob_cloud, NULL, &matched) == RGDESC_ERR_DIM_MISMATCH,
      "short match", "align");
  require_cond(matched.count == 3, "match count", "align");
  require_cond(matched.fit.rmsd == -3.0, "match fit", "align");

  rgdesc_align_fit_t fit = {0};
  rgdesc_align_fit_config_t translating = fit_codes(1u, 1u, 0u);
  require_cond(
      names_motion(rgdesc_align_fit(&ref_cloud, &mob_cloud, &translating, &fit)),
      "improper translation", "align");
  rgdesc_align_cloud_t one_ref, one_mob;
  fill_cloud(&one_ref, reference, 1);
  fill_cloud(&one_mob, mobile, 1);
  require_cond(
      names_motion(rgdesc_align_fit(&one_ref, &one_mob, &translating, &fit)), "single atom", "align");
  rgdesc_align_cloud_t empty = {0};
  empty.version.major = RGDESC_ABI_MAJOR;
  empty.version.minor = RGDESC_ABI_MINOR;
  require_cond(
      names_motion(rgdesc_align_fit(&empty, &empty, &translating, &fit)), "empty cloud", "align");
  require_cond(
      names_motion(rgdesc_align_fit_batch(&ref_cloud, NULL, 0, &translating, NULL)),
      "empty batch", "align");
  require_cond(
      names_motion(rgdesc_align_fit_batch(&empty, NULL, 0, &translating, NULL)),
      "empty batch of an empty cloud", "align");

  double rmsd = -1.0;
  require_cond(
      names_motion(rgdesc_align_rmsd(&ref_cloud, &mob_cloud, &translating, 0u, &rmsd)),
      "aligned rmsd", "align");
  check_ok(rgdesc_align_rmsd(&ref_cloud, &mob_cloud, &translating, 1u, &rmsd), "direct rmsd");
  require_cond(rmsd > 0.0, "direct rmsd value", "align");

  const double frames[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                           0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  double matrix[4] = {-1.0, -1.0, -1.0, -1.0};
  check_ok(
      rgdesc_align_rmsd_matrix(frames, 2, 3, &translating, 1u, matrix), "direct rmsd matrix");
  require_cond(matrix[0] == 0.0 && matrix[3] == 0.0, "direct matrix diagonal", "align");
  require_cond(
      names_motion(rgdesc_align_rmsd_matrix(frames, 2, 3, &translating, 0u, matrix)),
      "aligned rmsd matrix", "align");
  double empty_matrix[1] = {-1.0};
  check_ok(
      rgdesc_align_rmsd_matrix(NULL, 0, 0, &translating, 1u, empty_matrix),
      "empty direct matrix");
  require_cond(
      names_motion(rgdesc_align_rmsd_matrix(NULL, 0, 0, &translating, 0u, empty_matrix)),
      "empty aligned matrix", "align");

  const double cell[] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
  ref_cloud.cell = cell;
  ref_cloud.periodic[0] = 1;
  rgdesc_align_fit_config_t periodic = fit_codes(1u, 0u, 0u);
  require_cond(
      names_cell(rgdesc_align_fit(&ref_cloud, &mob_cloud, &periodic, &fit)),
      "improper translate with a cell", "align");
  ref_cloud.periodic[0] = 0;
  check_ok(rgdesc_align_fit(&ref_cloud, &mob_cloud, &periodic, &fit), "no periodic axis");
  ref_cloud.cell = NULL;
  check_ok(rgdesc_align_fit(&ref_cloud, &mob_cloud, &periodic, &fit), "translate without a cell");
  rgdesc_align_fit_config_t either = fit_codes(2u, 1u, 0u);
  rgdesc_align_fit_config_t proper = fit_codes(0u, 1u, 0u);
  check_ok(rgdesc_align_fit(&ref_cloud, &mob_cloud, &either, &fit), "either");
  check_ok(rgdesc_align_fit(&ref_cloud, &mob_cloud, &proper, &fit), "proper");
  require_cond(fit.rmsd < 1e-8, "proper translation", "align");

  matched.capacity = 3;
  matched.reference_index = reference_index;
  matched.mobile_index = mobile_index;
  matched.distances = distances;
  rgdesc_align_match_config_t match_config = rgdesc_align_match_config_default();
  match_config.fit = translating;
  require_cond(
      names_motion(rgdesc_align_match(&ref_cloud, &mob_cloud, &match_config, &matched)),
      "match", "align");
}

int main(void) {
  test_oas_sample_count();
  test_abi_and_errors();
  test_soap_and_dlpack();
  test_ace_pair_steinhardt();
  test_sparse_environments();
  test_ini_and_toml_parsers();
  test_pullback_and_active_atoms();
  test_second_order_and_pullback_metric();
  test_structure();
  test_align();
  test_align_contract();
  printf("c_abi_test: ALL PASSED\n");
  return 0;
}
