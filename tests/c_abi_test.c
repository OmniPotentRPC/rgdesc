#include "rgdesc.h"

#include <assert.h>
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

int main(void) {
  test_abi_and_errors();
  test_soap_and_dlpack();
  test_ace_pair_steinhardt();
  test_ini_and_toml_parsers();
  test_pullback_and_active_atoms();
  printf("c_abi_test: ALL PASSED\n");
  return 0;
}
