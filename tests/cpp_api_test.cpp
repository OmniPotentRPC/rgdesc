#include "rgdesc.hpp"

#undef NDEBUG
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

void require_cond(bool cond, const char *ctx, const char *label) {
  if (!cond) {
    std::cerr << "FAIL [" << label << ":" << ctx << "]\n";
    std::exit(1);
  }
}

void verify_fd_and_adjoint(
    const rgdesc::Plan &plan,
    const std::vector<double> &positions,
    const std::vector<uint32_t> &species,
    const std::vector<uint8_t> &moving_mask,
    double tol = 1e-6) {
  auto sys = rgdesc::SystemView::free(positions, species, moving_mask);
  const auto res = plan.eval_with_jacobian(sys);
  const auto vals = plan.eval(sys);
  assert(res.dim == vals.size());
  for (size_t i = 0; i < res.dim; ++i) {
    assert(std::abs(res.values[i] - vals[i]) < 1e-12);
  }

  std::vector<double> pos_buf = positions;
  const size_t n_atoms = positions.size() / 3u;
  constexpr double h = 1e-6;
  size_t mov_slot = 0;
  for (size_t a = 0; a < n_atoms; ++a) {
    if (!moving_mask.empty() && moving_mask[a] == 0u) {
      continue;
    }
    for (size_t ax = 0; ax < 3u; ++ax) {
      const double orig = pos_buf[3u * a + ax];
      pos_buf[3u * a + ax] = orig + h;
      const auto vp = plan.eval(rgdesc::SystemView::free(pos_buf, species, moving_mask));
      pos_buf[3u * a + ax] = orig - h;
      const auto vm = plan.eval(rgdesc::SystemView::free(pos_buf, species, moving_mask));
      pos_buf[3u * a + ax] = orig;

      const size_t col = 3u * mov_slot + ax;
      for (size_t r = 0; r < res.dim; ++r) {
        const double fd = (vp[r] - vm[r]) / (2.0 * h);
        const double analytic = res.jac(r, col);
        assert(std::abs(analytic - fd) < tol * (1.0 + std::abs(fd)));
      }
    }
    ++mov_slot;
  }

  /* Adjoint identity <J v, u> == <v, J^T u> */
  std::vector<double> v(res.n_dof);
  std::vector<double> u(res.dim);
  for (size_t c = 0; c < res.n_dof; ++c) {
    v[c] = std::sin(0.29 * static_cast<double>(c + 1));
  }
  for (size_t r = 0; r < res.dim; ++r) {
    u[r] = std::cos(0.43 * static_cast<double>(r + 1));
  }

  const auto jv = plan.jvp(sys, v);
  const auto jtu = plan.vjp(sys, u);
  assert(jv.size() == res.dim);
  assert(jtu.size() == res.n_dof);

  double lhs = 0.0;
  double rhs = 0.0;
  for (size_t r = 0; r < res.dim; ++r) {
    lhs += jv[r] * u[r];
  }
  for (size_t c = 0; c < res.n_dof; ++c) {
    rhs += v[c] * jtu[c];
  }
  assert(std::abs(lhs - rhs) < 1e-11 * (1.0 + std::abs(lhs)));
}

void test_soap_ace_pair_steinhardt() {
  const std::vector<double> pos = {
      0.0, 0.0, 0.0,
      1.15, 0.12, -0.05,
      -0.95, 0.78, 0.33,
      0.42, -1.04, 0.89,
  };
  const std::vector<uint32_t> species = {6u, 7u, 1u, 1u};
  const std::vector<uint32_t> vocab = {1u, 6u, 7u};
  const std::vector<uint8_t> mask = {1u, 1u, 1u, 0u};

  auto soap_cfg = rgdesc_soap_config_default();
  soap_cfg.cutoff = 4.0;
  soap_cfg.max_radial = 4u;
  soap_cfg.max_angular = 3u;
  soap_cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
  soap_cfg.species_vocab = vocab.data();
  soap_cfg.n_species = vocab.size();

  auto soap = rgdesc::Plan::soap(soap_cfg);
  assert(soap.digest_hex().size() == 64u);
  verify_fd_and_adjoint(soap, pos, species, mask);

  /* DLPack RAII check */
  const auto sys = rgdesc::SystemView::free(pos, species, mask);
  const auto expected = soap.eval(sys);
  auto tensor = soap.eval_dlpack(sys);
  assert(tensor);
  assert(tensor.ndim() == 1);
  assert(tensor.size() == expected.size());
  const auto tspan = tensor.span();
  for (size_t i = 0; i < expected.size(); ++i) {
    assert(std::abs(tspan[i] - expected[i]) < 1e-12);
  }

  /* ACE */
  auto ace_cfg = rgdesc_ace_config_default();
  ace_cfg.cutoff = 4.0;
  ace_cfg.max_radial = 3u;
  ace_cfg.max_angular = 3u;
  ace_cfg.radial_basis = RGDESC_RADIAL_CHEBYSHEV;
  ace_cfg.species_vocab = vocab.data();
  ace_cfg.n_species = vocab.size();
  auto ace = rgdesc::Plan::ace(ace_cfg);
  verify_fd_and_adjoint(ace, pos, species, mask);

  /* Inverse distance & Morse */
  auto inv = rgdesc::Plan::invdist();
  verify_fd_and_adjoint(inv, pos, {}, mask);

  auto morse = rgdesc::Plan::morse();
  verify_fd_and_adjoint(morse, pos, {}, mask);

  /* Pair, angular and chiral features */
  const auto pac = rgdesc::Plan::pair_angular_chiral();
  assert(pac.eval(sys).size() == 12u + 8u + 1u);
  verify_fd_and_adjoint(pac, pos, {}, mask);

  auto pac_cfg = rgdesc_pair_angular_chiral_config_default();
  pac_cfg.n_radial_bins = 5u;
  pac_cfg.n_angular_bins = 0u;
  pac_cfg.include_chiral = 0u;
  assert(rgdesc::Plan::pair_angular_chiral(pac_cfg).eval(sys).size() == 5u);

  /* Steinhardt */
  const std::array<uint32_t, 2> l_vals = {4u, 6u};
  auto st_cfg = rgdesc_steinhardt_config_default();
  st_cfg.cutoff = 3.0;
  st_cfg.smoothing_width = 0.5;
  st_cfg.aggregation = RGDESC_AGG_SYSTEM_MEAN;
  st_cfg.averaged_qbar = 1u;
  st_cfg.l_values = l_vals.data();
  st_cfg.n_l_values = l_vals.size();
  auto st = rgdesc::Plan::steinhardt(st_cfg);
  verify_fd_and_adjoint(st, pos, {}, {});
}

void test_sparse_environments() {
  /* The second atom is frozen, and the last one is out of range of all others. */
  const std::vector<double> pos = {
      0.0, 0.0, 0.0,
      1.15, 0.12, -0.05,
      -0.95, 0.78, 0.33,
      0.0, 20.0, 0.0,
  };
  const std::vector<uint32_t> species = {6u, 7u, 1u, 8u};
  const std::vector<uint8_t> mask = {1u, 0u, 1u, 1u};
  const std::vector<std::vector<size_t>> expected_support = {{0u, 1u}, {0u, 1u}, {0u, 1u}, {2u}};
  const auto sys = rgdesc::SystemView::free(pos, species, mask);

  auto cfg = rgdesc_soap_config_default();
  cfg.max_radial = 3u;
  cfg.max_angular = 2u;
  cfg.normalization = RGDESC_NORM_L2_UNIT;
  const auto mean = rgdesc::Plan::soap(cfg);
  cfg.aggregation = RGDESC_AGG_PER_ATOM;
  const auto dense = rgdesc::Plan::soap(cfg).eval_with_jacobian(sys);

  auto temporary = mean.eval_sparse(sys);
  const rgdesc::SparseEnvironments sparse = std::move(temporary);
  require_cond(!temporary && temporary.n_centers() == 0u, "moved from", "sparse");
  require_cond(static_cast<bool>(sparse) && sparse.n_centers() == 4u, "centres", "sparse");
  const size_t d = sparse.d_atom();
  require_cond(4u * d == dense.dim, "features of one centre", "sparse");

  for (size_t c = 0; c < sparse.n_centers(); ++c) {
    require_cond(sparse.center_index(c) == c, "centre index", "sparse");
    require_cond(sparse.center_species(c) == species[c], "centre species", "sparse");
    const auto support = sparse.support(c);
    require_cond(std::ranges::equal(support, expected_support[c]), "support", "sparse");
    const auto features = sparse.features(c);
    require_cond(features.size() == d, "features size", "sparse");
    for (size_t f = 0; f < d; ++f) {
      require_cond(features[f] == dense.values[c * d + f], "features", "sparse");
    }
    for (size_t slot = 0; slot < 3u; ++slot) {
      const auto found = std::ranges::find(support, slot);
      for (size_t xyz = 0; xyz < 3u; ++xyz) {
        for (size_t f = 0; f < d; ++f) {
          const auto k = static_cast<size_t>(found - support.begin());
          const double got = k < support.size() ? sparse.derivative(c, k, xyz)[f] : 0.0;
          require_cond(got == dense.jac(c * d + f, 3u * slot + xyz), "derivative", "sparse");
        }
      }
    }
  }

  bool threw = false;
  try {
    (void)rgdesc::Plan::morse().eval_sparse(sys);
  } catch (const rgdesc::Error &e) {
    threw = (e.status() == RGDESC_ERR_INVALID_CONFIG);
  }
  require_cond(threw, "Morse plan throws", "sparse");
}

void test_periodic_and_config_parsers() {
  const std::vector<double> pos = {
      0.3, 0.4, 0.2,
      1.8, 0.5, 0.4,
      0.9, 1.9, 0.7,
      2.4, 1.7, 2.1,
  };
  const std::array<double, 9> cell = {
      4.5, 0.0, 0.0,
      0.6, 4.3, 0.0,
      0.2, 0.3, 4.4,
  };
  const auto pbc_sys = rgdesc::SystemView::triclinic(pos, cell, {true, true, true});

  rgdesc_soap_config_t wire_cfg = rgdesc_soap_config_default();
  wire_cfg.cutoff = 3.5;
  wire_cfg.smoothing_width = 0.5;
  wire_cfg.max_radial = 3u;
  wire_cfg.max_angular = 2u;
  const auto capnp_bytes = rgdesc::Plan::soap_config_to_capnp(wire_cfg);
  auto capnp_plan = rgdesc::Plan::from_capnp(capnp_bytes);
  const auto capnp_vals = capnp_plan.eval(pbc_sys);
  assert(!capnp_vals.empty());
  const auto direct_vals = rgdesc::Plan::soap(wire_cfg).eval(pbc_sys);
  assert(capnp_vals.size() == direct_vals.size());
  for (size_t i = 0; i < capnp_vals.size(); ++i) {
    assert(std::abs(capnp_vals[i] - direct_vals[i]) < 1e-12);
  }

  /* ABI mismatch throws rgdesc::Error */
  bool threw = false;
  try {
    auto bad_cfg = rgdesc_soap_config_default();
    bad_cfg.version.major = RGDESC_ABI_MAJOR + 7u;
    (void)rgdesc::Plan::soap(bad_cfg);
  } catch (const rgdesc::Error &e) {
    threw = (e.status() == RGDESC_ERR_ABI_MISMATCH);
  }
  assert(threw);
}

void test_pullback_and_active_atoms() {
  const std::vector<double> jac = {
      1.0, 0.0, 0.0, -1.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0, -1.0, 0.0,
  };
  const std::vector<double> desired = {0.4, -0.2};
  const std::vector<uint8_t> frozen = {0u, 0u, 1u, 0u, 0u, 1u};
  auto cfg = rgdesc_pullback_config_default();
  cfg.damping = 1e-4;
  cfg.trust_radius = 10.0;

  const auto pb = rgdesc::pullback(jac, 2u, 6u, desired, {}, frozen, true, cfg);
  assert(pb.step.size() == 6u);
  assert(pb.step[2] == 0.0 && pb.step[5] == 0.0);
  assert(std::abs(pb.step[0] + pb.step[3]) < 1e-12);
  assert(std::abs(pb.step[1] + pb.step[4]) < 1e-12);
  assert(pb.residual < 1e-3);
  assert(!pb.clipped);

  constexpr size_t n_atoms = 20u;
  constexpr size_t d_atom = 4u;
  std::vector<double> a(n_atoms * d_atom, 0.0);
  std::vector<double> b(n_atoms * d_atom, 0.0);
  for (size_t i = 0; i < 19u; ++i) {
    const double eps = static_cast<double>(i) * 1e-3;
    a[i * d_atom + 0u] = 1.0 + eps;
    a[i * d_atom + 1u] = 2.0 - eps;
    b[i * d_atom + 0u] = 1.0;
    b[i * d_atom + 1u] = 2.0;
  }
  a[19u * d_atom + 0u] = 5.0;
  a[19u * d_atom + 1u] = 6.0;
  b[19u * d_atom + 0u] = 1.0;
  b[19u * d_atom + 1u] = 2.0;

  const auto single = rgdesc::active_atoms(a, n_atoms, d_atom, 3.0);
  assert(single.mask[19] == 1u);
  assert(single.scores[19] > 3.0);

  const auto diff = rgdesc::active_atoms(a, b, n_atoms, d_atom, 3.0);
  assert(diff.mask[19] == 1u);
  assert(diff.scores[19] > 3.0);
}

std::vector<double> center_tangent(const std::vector<double> &raw) {
  std::vector<double> out = raw;
  const size_t n_atoms = raw.size() / 3u;
  for (size_t ax = 0u; ax < 3u; ++ax) {
    double mean = 0.0;
    for (size_t a = 0u; a < n_atoms; ++a) {
      mean += raw[3u * a + ax];
    }
    mean /= static_cast<double>(n_atoms);
    for (size_t a = 0u; a < n_atoms; ++a) {
      out[3u * a + ax] -= mean;
    }
  }
  return out;
}

std::vector<double> apply_sym_hess(const std::vector<double> &vec_in) {
  const size_t n_dof = vec_in.size();
  std::vector<double> out(n_dof, 0.0);
  for (size_t i = 0u; i < n_dof; ++i) {
    double acc = 0.0;
    for (size_t j = 0u; j < n_dof; ++j) {
      const double a_ij = ((i == j) ? 2.0 : 0.0) +
          0.25 * std::cos(0.43 * static_cast<double>((i + 1u) * (j + 1u)));
      acc += a_ij * vec_in[j];
    }
    out[i] = acc;
  }
  return out;
}

void verify_second_order_and_metric(
    const rgdesc::Plan &plan,
    const std::vector<double> &positions,
    const std::vector<uint32_t> &species,
    const char *label) {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  // 2^12 * eps (~9.09e-13 < 1e-12) for exact bilinear / adjoint identities.
  const double tol_dual = std::ldexp(eps, 12);
  // 2^16 * eps (~1.46e-11) for Cholesky-factored pullback metric identities.
  const double tol_solve = std::ldexp(eps, 16);
  // O(eps^(1/3)) optimal central FD step and derived FD tolerance.
  const double fd_step = 0.25 * std::cbrt(eps);
  const double tol_fd = 4.0 * std::cbrt(eps);

  require_cond(plan.supports_second_order(), "supports_second_order", label);

  const auto sys = rgdesc::SystemView::free(positions, species);
  const size_t n_atoms = sys.n_atoms();
  const size_t n_dof = 3u * n_atoms;
  const size_t dim = plan.dim(sys);
  require_cond(dim > 0u, "dim > 0", label);

  std::vector<double> u_raw(n_dof);
  std::vector<double> v_raw(n_dof);
  std::vector<double> w_raw(n_dof);
  std::vector<double> euc_grad(n_dof);
  for (size_t i = 0u; i < n_dof; ++i) {
    u_raw[i] = 0.25 * std::sin(0.71 * static_cast<double>(i + 1u));
    v_raw[i] = 0.25 * std::cos(1.13 * static_cast<double>(i + 1u));
    w_raw[i] = 0.25 * std::sin(1.79 * static_cast<double>(i + 1u) + 0.5);
    euc_grad[i] = std::cos(0.53 * static_cast<double>(i + 1u));
  }
  const auto u = center_tangent(u_raw);
  const auto v = center_tangent(v_raw);
  const auto w_tan = center_tangent(w_raw);

  // 1. Directional second derivative: Schwarz symmetry + central FD vs JVP
  const auto d2_uv = plan.directional_second_derivative(sys, u, v);
  const auto d2_vu = plan.directional_second_derivative(sys, v, u);
  require_cond(d2_uv.size() == dim && d2_vu.size() == dim, "d2 sizes", label);
  for (size_t r = 0u; r < dim; ++r) {
    require_cond(std::isfinite(d2_uv[r]), "d2_uv finite", label);
    require_cond(
        std::abs(d2_uv[r] - d2_vu[r]) <= tol_dual * (1.0 + std::abs(d2_uv[r])),
        "d2 bilinear symmetry",
        label);
  }

  std::vector<double> pos_p = positions;
  std::vector<double> pos_m = positions;
  for (size_t i = 0u; i < n_dof; ++i) {
    pos_p[i] += fd_step * u[i];
    pos_m[i] -= fd_step * u[i];
  }
  const auto jvp_p = plan.jvp(rgdesc::SystemView::free(pos_p, species), v);
  const auto jvp_m = plan.jvp(rgdesc::SystemView::free(pos_m, species), v);
  for (size_t r = 0u; r < dim; ++r) {
    const double fd = (jvp_p[r] - jvp_m[r]) / (2.0 * fd_step);
    require_cond(
        std::abs(d2_uv[r] - fd) <= tol_fd * (1.0 + std::abs(fd)),
        "d2 central FD vs JVP",
        label);
  }

  // 2. Weighted Hessian-vector product adjoint duality: <u, H(w, v)> == <w, D^2 p[u, v]>
  std::vector<double> w_desc(dim);
  for (size_t r = 0u; r < dim; ++r) {
    w_desc[r] = std::sin(0.37 * static_cast<double>(r + 1u));
  }
  const auto hwv = plan.weighted_hessian_vec(sys, w_desc, v);
  require_cond(hwv.size() == n_dof, "hwv size", label);
  double dual_lhs = 0.0;
  double dual_rhs = 0.0;
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(std::isfinite(hwv[i]), "hwv finite", label);
    dual_lhs += u[i] * hwv[i];
  }
  for (size_t r = 0u; r < dim; ++r) {
    dual_rhs += w_desc[r] * d2_uv[r];
  }
  require_cond(
      std::abs(dual_lhs - dual_rhs) <= tol_dual * (1.0 + std::abs(dual_lhs)),
      "weighted_hessian_vec adjoint duality",
      label);

  // 3. PullbackMetric with parameter-free OAS (damping == 0.0) & move semantics
  auto metric_tmp = rgdesc::PullbackMetric::create(plan, sys, {}, {}, true, 0.0);
  require_cond(static_cast<bool>(metric_tmp), "metric_tmp valid", label);
  const rgdesc::PullbackMetric metric = std::move(metric_tmp);
  require_cond(!metric_tmp && static_cast<bool>(metric), "metric move semantics", label);

  const double eff_lam = metric.eff_damping();
  const auto oas_rho = metric.oas_rho();
  const double tr_g = metric.trace_gram();
  require_cond(std::isfinite(eff_lam) && eff_lam > 0.0, "eff_damping > 0", label);
  require_cond(
      oas_rho.has_value() && std::isfinite(*oas_rho) && *oas_rho > 0.0 && *oas_rho <= 1.0,
      "oas_rho in (0, 1]",
      label);
  require_cond(std::isfinite(tr_g) && tr_g > 0.0, "trace_gram > 0", label);
  require_cond(metric.free_dim() == n_dof - 3u, "free_dim", label);
  require_cond(metric.n_dof() == n_dof, "n_dof", label);

  // Inner product & norm
  const double ip_vv = metric.metric_inner(v, v);
  const double norm_v = metric.metric_norm(v);
  require_cond(
      std::abs(norm_v * norm_v - ip_vv) <= tol_dual * (1.0 + ip_vv),
      "norm^2 == inner",
      label);

  // Riemannian gradient duality: <u, g_R>_G == <u, g>_2
  const auto rgrad = metric.riemannian_gradient(euc_grad);
  const double ip_u_rgrad = metric.metric_inner(u, rgrad);
  double euc_ip = 0.0;
  for (size_t i = 0u; i < n_dof; ++i) {
    euc_ip += u[i] * euc_grad[i];
  }
  require_cond(
      std::abs(ip_u_rgrad - euc_ip) <= tol_solve * (1.0 + std::abs(euc_ip)),
      "riemannian_gradient duality",
      label);

  // Christoffel symmetry & zero net translation
  const auto gamma_uv = metric.christoffel(plan, sys, u, v);
  const auto gamma_vu = metric.christoffel(plan, sys, v, u);
  const auto gamma_vv = metric.christoffel(plan, sys, v, v);
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(std::isfinite(gamma_uv[i]), "gamma_uv finite", label);
    require_cond(
        std::abs(gamma_uv[i] - gamma_vu[i]) <= tol_dual * (1.0 + std::abs(gamma_uv[i])),
        "christoffel symmetry",
        label);
  }
  for (size_t ax = 0u; ax < 3u; ++ax) {
    double net_t = 0.0;
    for (size_t a = 0u; a < n_atoms; ++a) {
      net_t += gamma_uv[3u * a + ax];
    }
    require_cond(std::abs(net_t) <= tol_solve, "christoffel zero translation", label);
  }

  // Geodesic retraction & normal curvature consistency
  const auto retr = metric.geodesic_retract(plan, sys, v);
  require_cond(retr.step.size() == n_dof, "retract step size", label);
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(std::isfinite(retr.step[i]), "retract step finite", label);
    require_cond(
        std::abs(retr.step[i] - (v[i] - 0.5 * gamma_vv[i])) <= tol_dual * (1.0 + std::abs(v[i])),
        "retract step formula",
        label);
  }

  const auto nc = metric.normal_curvature(plan, sys, v);
  require_cond(std::isfinite(nc.kappa_normal) && nc.kappa_normal >= 0.0, "kappa_normal >= 0", label);
  require_cond(
      std::abs(retr.kappa_normal - nc.kappa_normal) <= tol_dual * (1.0 + std::abs(nc.kappa_normal)),
      "retract/normal_curvature kappa parity",
      label);
  require_cond(
      std::abs(retr.acceleration_ratio - nc.acceleration_ratio) <=
          tol_dual * (1.0 + std::abs(nc.acceleration_ratio)),
      "retract/normal_curvature accel parity",
      label);
  if (nc.kappa_normal > eps) {
    require_cond(
        std::abs(nc.curvature_radius - 1.0 / nc.kappa_normal) <=
            tol_dual * (1.0 + std::abs(nc.curvature_radius)),
        "curvature_radius == 1 / kappa_normal",
        label);
  }

  // Parallel transport: w_H - Gamma[v_H, w_H]
  const auto gamma_vw = metric.christoffel(plan, sys, v, w_tan);
  const auto pt_vec = metric.parallel_transport(plan, sys, v, w_tan);
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(std::isfinite(pt_vec[i]), "pt_vec finite", label);
    require_cond(
        std::abs(pt_vec[i] - (w_tan[i] - gamma_vw[i])) <= tol_dual * (1.0 + std::abs(w_tan[i])),
        "parallel_transport formula",
        label);
  }

  // Riemannian HVP self-adjointness: <u, Hess_G E[v]>_G == <v, Hess_G E[u]>_G
  const auto hu = apply_sym_hess(u);
  const auto hv = apply_sym_hess(v);
  const auto rhvp_u = metric.riemannian_hvp(plan, sys, euc_grad, hu, u);
  const auto rhvp_v = metric.riemannian_hvp(plan, sys, euc_grad, hv, v);
  const double sym_lhs = metric.metric_inner(u, rhvp_v);
  const double sym_rhs = metric.metric_inner(v, rhvp_u);
  require_cond(
      std::abs(sym_lhs - sym_rhs) <= tol_solve * (1.0 + std::abs(sym_lhs)),
      "riemannian_hvp self-adjointness",
      label);

  // Sectional curvature: K = R / area_sq, 2-plane basis invariance, collinear exception
  const auto sc1 = metric.sectional_curvature(plan, sys, u, v);
  require_cond(
      std::isfinite(sc1.sectional_curvature) && std::isfinite(sc1.riemann_uvvu) &&
          std::isfinite(sc1.area_sq) && sc1.area_sq > 0.0,
      "sectional finite and area_sq > 0",
      label);
  require_cond(
      std::abs(sc1.sectional_curvature - sc1.riemann_uvvu / sc1.area_sq) <=
          tol_dual * (1.0 + std::abs(sc1.sectional_curvature)),
      "K == R / area_sq",
      label);

  std::vector<double> u2(n_dof);
  std::vector<double> v2(n_dof);
  for (size_t i = 0u; i < n_dof; ++i) {
    u2[i] = u[i] + 0.6 * v[i];
    v2[i] = -0.4 * u[i] + 1.3 * v[i];
  }
  const auto sc2 = metric.sectional_curvature(plan, sys, u2, v2);
  require_cond(
      std::abs(sc1.sectional_curvature - sc2.sectional_curvature) <=
          tol_solve * (1.0 + std::abs(sc1.sectional_curvature)),
      "sectional 2-plane basis invariance",
      label);

  bool collinear_threw = false;
  try {
    (void)metric.sectional_curvature(plan, sys, u, u);
  } catch (const rgdesc::Error &e) {
    collinear_threw = (e.status() == RGDESC_ERR_INVALID_GEOMETRY);
  }
  require_cond(collinear_threw, "collinear sectional throws RGDESC_ERR_INVALID_GEOMETRY", label);

  // Curvature-adaptive geodesic retraction: unclipped, clipped, zero velocity, dim mismatch
  const std::vector<double> v_zero(n_dof, 0.0);
  std::vector<double> u_twice(n_dof, 0.0);
  for (size_t i = 0u; i < n_dof; ++i) {
    u_twice[i] = 2.0 * u[i];
  }

  const rgdesc::PullbackMetric *adap_metric = &metric;
  std::optional<rgdesc::PullbackMetric> metric_curv;
  double adap_norm_v = norm_v;
  auto adap_nc = nc;
  const std::vector<double> *adap_gamma_vv = &gamma_vv;
  std::vector<double> gamma_vv_curv;
  double rate = std::fmax(nc.kappa_normal * norm_v, 0.5 * nc.acceleration_ratio);

  // When OAS saturates at rho == 1 (n_samples < k_free on small free clusters),
  // G_OAS = mean_diag * I_k is flat Euclidean space: verify flat invariants on
  // the OAS metric, then verify curvature clipping on fixed damping = 0.25.
  if (*oas_rho >= 1.0 - tol_dual) {
    require_cond(rate <= tol_solve, "flat OAS curvature rate == 0", label);
    const auto adap_flat = metric.curvature_adaptive_retract(plan, sys, v);
    require_cond(
        std::abs(adap_flat.step_scale - 1.0) <= tol_dual && !adap_flat.clipped,
        "flat OAS unclipped",
        label);
    require_cond(
        std::abs(adap_flat.kappa_normal) <= tol_solve &&
            std::isinf(adap_flat.curvature_radius) && adap_flat.curvature_radius > 0.0,
        "flat OAS zero curvature and +Inf radius",
        label);
    for (size_t i = 0u; i < n_dof; ++i) {
      require_cond(
          std::abs(adap_flat.step[i] - v[i]) <= tol_solve * (1.0 + std::abs(v[i])),
          "flat OAS step == v",
          label);
    }

    metric_curv.emplace(rgdesc::PullbackMetric::create(plan, sys, {}, {}, true, 0.25));
    adap_metric = &(*metric_curv);
    adap_norm_v = adap_metric->metric_norm(v);
    adap_nc = adap_metric->normal_curvature(plan, sys, v);
    gamma_vv_curv = adap_metric->christoffel(plan, sys, v, v);
    adap_gamma_vv = &gamma_vv_curv;
    rate = std::fmax(adap_nc.kappa_normal * adap_norm_v, 0.5 * adap_nc.acceleration_ratio);
  }

  require_cond(rate > eps, "curvature rate > eps", label);
  const double s_small = 0.25 / (1.0 + rate);
  const double s_large = 4.0 / rate;
  std::vector<double> v_small(n_dof, 0.0);
  std::vector<double> v_large(n_dof, 0.0);
  for (size_t i = 0u; i < n_dof; ++i) {
    v_small[i] = s_small * v[i];
    v_large[i] = s_large * v[i];
  }

  const auto adap_small = adap_metric->curvature_adaptive_retract(plan, sys, v_small);
  require_cond(adap_small.step.size() == n_dof, "adap_small step size", label);
  require_cond(std::abs(adap_small.step_scale - 1.0) <= tol_dual, "adap_small scale == 1", label);
  require_cond(!adap_small.clipped, "adap_small unclipped", label);
  require_cond(
      std::abs(adap_small.kappa_normal - adap_nc.kappa_normal) <=
          tol_dual * (1.0 + adap_nc.kappa_normal),
      "adap_small kappa parity",
      label);
  for (size_t i = 0u; i < n_dof; ++i) {
    const double lin = s_small * v[i];
    const double quad = 0.5 * s_small * s_small * (*adap_gamma_vv)[i];
    const double expected = lin - quad;
    require_cond(
        std::abs(adap_small.step[i] - expected) <=
            tol_solve * (1.0 + std::abs(lin) + std::abs(quad)),
        "adap_small step formula",
        label);
  }

  const auto adap_large = adap_metric->curvature_adaptive_retract(plan, sys, v_large);
  require_cond(adap_large.clipped, "adap_large clipped", label);
  require_cond(
      adap_large.step_scale > 0.0 && adap_large.step_scale < 1.0,
      "adap_large scale in (0, 1)",
      label);
  require_cond(std::abs(adap_large.step_scale - 0.25) <= tol_solve, "adap_large scale == 0.25", label);
  const double eff_scale = adap_large.step_scale * s_large;
  require_cond(
      adap_large.kappa_normal * eff_scale * adap_norm_v <= 1.0 + tol_solve,
      "adap_large normal deflection <= 1",
      label);
  if (adap_large.kappa_normal > eps) {
    require_cond(
        std::abs(adap_large.curvature_radius - 1.0 / adap_large.kappa_normal) <=
            tol_dual * (1.0 + std::abs(adap_large.curvature_radius)),
        "adap_large curvature_radius == 1 / kappa",
        label);
  }
  for (size_t i = 0u; i < n_dof; ++i) {
    const double lin = eff_scale * v[i];
    const double quad = 0.5 * eff_scale * eff_scale * (*adap_gamma_vv)[i];
    const double expected = lin - quad;
    require_cond(
        std::abs(adap_large.step[i] - expected) <=
            tol_solve * (1.0 + std::abs(lin) + std::abs(quad)),
        "adap_large step formula",
        label);
  }

  const auto adap_zero = adap_metric->curvature_adaptive_retract(plan, sys, v_zero);
  require_cond(
      std::abs(adap_zero.step_scale - 1.0) <= tol_dual && !adap_zero.clipped,
      "adap_zero unclipped",
      label);
  require_cond(
      std::abs(adap_zero.kappa_normal) <= tol_dual &&
          std::isinf(adap_zero.curvature_radius) && adap_zero.curvature_radius > 0.0,
      "adap_zero flat radius inf",
      label);
  for (size_t i = 0u; i < n_dof; ++i) {
    require_cond(std::abs(adap_zero.step[i]) <= tol_dual, "adap_zero step == 0", label);
  }

  // Intrinsic Ricci curvature: ratio, quadratic scaling, zero tangent
  const double ip_uu = metric.metric_inner(u, u);
  require_cond(ip_uu > 0.0, "ip_uu > 0", label);
  const auto ric = metric.ricci_curvature(plan, sys, u);
  require_cond(
      std::isfinite(ric.ricci_uu) && std::isfinite(ric.normalized_ricci) &&
          std::isfinite(ric.mean_curvature_norm) && ric.mean_curvature_norm >= 0.0,
      "ricci finite",
      label);
  require_cond(
      std::abs(ric.normalized_ricci - ric.ricci_uu / ip_uu) <=
          tol_solve * (1.0 + std::abs(ric.normalized_ricci)),
      "normalized_ricci == ricci_uu / ||u||_G^2",
      label);

  const auto ric_2u = metric.ricci_curvature(plan, sys, u_twice);
  require_cond(
      std::abs(ric_2u.ricci_uu - 4.0 * ric.ricci_uu) <=
          tol_solve * (1.0 + std::abs(ric_2u.ricci_uu)),
      "ricci quadratic scaling",
      label);
  require_cond(
      std::abs(ric_2u.normalized_ricci - ric.normalized_ricci) <=
          tol_solve * (1.0 + std::abs(ric.normalized_ricci)),
      "normalized_ricci scale invariance",
      label);

  const auto ric_zero = metric.ricci_curvature(plan, sys, v_zero);
  require_cond(
      std::abs(ric_zero.ricci_uu) <= tol_dual && std::abs(ric_zero.normalized_ricci) <= tol_dual,
      "ricci(0) == 0",
      label);

  // Intrinsic scalar curvature: Gauss identity, mean curvature parity, mean K
  const auto scal = metric.scalar_curvature(plan, sys);
  require_cond(
      std::isfinite(scal.scalar_curvature) && std::isfinite(scal.mean_curvature_norm) &&
          scal.mean_curvature_norm >= 0.0 && std::isfinite(scal.frobenius_ii_sq) &&
          scal.frobenius_ii_sq >= 0.0 && std::isfinite(scal.mean_sectional_curvature),
      "scalar_curvature finite",
      label);
  require_cond(
      std::abs(ric.mean_curvature_norm - scal.mean_curvature_norm) <=
          tol_solve * (1.0 + scal.mean_curvature_norm),
      "ricci/scalar mean_curvature_norm parity",
      label);
  require_cond(
      std::abs(
          (scal.mean_curvature_norm * scal.mean_curvature_norm - scal.frobenius_ii_sq) -
          scal.scalar_curvature) <=
          tol_solve * (1.0 + std::abs(scal.scalar_curvature) + scal.frobenius_ii_sq),
      "Gauss scalar curvature identity",
      label);
  const size_t k_free = metric.free_dim();
  require_cond(k_free >= 2u, "k_free >= 2", label);
  const double expected_mean_k =
      scal.scalar_curvature / static_cast<double>(k_free * (k_free - 1u));
  require_cond(
      std::abs(scal.mean_sectional_curvature - expected_mean_k) <=
          tol_dual * (1.0 + std::abs(scal.mean_sectional_curvature)),
      "mean_sectional_curvature == S / (k*(k-1))",
      label);

  bool adap_dim_threw = false;
  try {
    const std::vector<double> bad_v(n_dof - 1u, 0.0);
    (void)metric.curvature_adaptive_retract(plan, sys, bad_v);
  } catch (const rgdesc::Error &e) {
    adap_dim_threw = (e.status() == RGDESC_ERR_DIM_MISMATCH);
  }
  require_cond(adap_dim_threw, "adaptive retract dim mismatch throws", label);

  bool ricci_dim_threw = false;
  try {
    const std::vector<double> bad_u(n_dof - 1u, 0.0);
    (void)metric.ricci_curvature(plan, sys, bad_u);
  } catch (const rgdesc::Error &e) {
    ricci_dim_threw = (e.status() == RGDESC_ERR_DIM_MISMATCH);
  }
  require_cond(ricci_dim_threw, "ricci dim mismatch throws", label);

  // 4. Explicit damping, custom weights, and frozen coordinate
  const std::vector<double> custom_w(dim, 1.5);
  std::vector<uint8_t> frozen(n_dof, 0u);
  frozen[2] = 1u;
  const auto metric_fixed = rgdesc::PullbackMetric::create(
      plan, sys, custom_w, frozen, false, 0.25);
  require_cond(
      std::abs(metric_fixed.eff_damping() - 0.25) <= tol_dual,
      "fixed eff_damping",
      label);
  require_cond(!metric_fixed.oas_rho().has_value(), "fixed oas_rho nullopt", label);
  require_cond(metric_fixed.free_dim() == n_dof - 1u, "fixed free_dim", label);
  const auto gamma_f = metric_fixed.christoffel(plan, sys, u, v);
  require_cond(
      std::isfinite(gamma_f[2]) && std::abs(gamma_f[2]) <= 0.0,
      "frozen coordinate zeroed",
      label);
}

void test_second_order_and_pullback_metric() {
  const rgdesc::Plan empty_plan;
  require_cond(!empty_plan.supports_second_order(), "empty plan no 2nd order", "null");

  const std::vector<double> pos = {
      0.0, 0.0, 0.0,
      1.35, 0.12, -0.08,
      -0.45, 1.38, 0.31,
      0.28, -0.52, 1.44,
  };
  const std::vector<uint32_t> species = {6u, 7u, 1u, 1u};
  const std::vector<uint32_t> vocab = {1u, 6u, 7u};

  // SOAP
  auto soap_cfg = rgdesc_soap_config_default();
  soap_cfg.cutoff = 4.0;
  soap_cfg.smoothing_width = 0.5;
  soap_cfg.gaussian_width = 0.35;
  soap_cfg.max_radial = 3u;
  soap_cfg.max_angular = 2u;
  soap_cfg.normalization = RGDESC_NORM_NONE;
  soap_cfg.species_vocab = vocab.data();
  soap_cfg.n_species = vocab.size();
  const auto soap = rgdesc::Plan::soap(soap_cfg);
  verify_second_order_and_metric(soap, pos, species, "soap");

  // ACE
  auto ace_cfg = rgdesc_ace_config_default();
  ace_cfg.cutoff = 4.0;
  ace_cfg.smoothing_width = 0.5;
  ace_cfg.gaussian_width = 0.35;
  ace_cfg.max_radial = 3u;
  ace_cfg.max_angular = 2u;
  ace_cfg.radial_basis = RGDESC_RADIAL_CHEBYSHEV;
  ace_cfg.normalization = RGDESC_NORM_NONE;
  ace_cfg.species_vocab = vocab.data();
  ace_cfg.n_species = vocab.size();
  const auto ace = rgdesc::Plan::ace(ace_cfg);
  verify_second_order_and_metric(ace, pos, species, "ace");

  // Morse
  const auto morse = rgdesc::Plan::morse();
  verify_second_order_and_metric(morse, pos, {}, "morse");

  // Error-path validation (dim mismatch and negative damping)
  bool dim_threw = false;
  try {
    const std::vector<double> u_bad(pos.size(), 0.0);
    const std::vector<double> v_bad(pos.size() - 1u, 0.0);
    (void)morse.directional_second_derivative(rgdesc::SystemView::free(pos), u_bad, v_bad);
  } catch (const rgdesc::Error &e) {
    dim_threw = (e.status() == RGDESC_ERR_DIM_MISMATCH);
  }
  require_cond(dim_threw, "mismatched u/v throws RGDESC_ERR_DIM_MISMATCH", "morse");

  bool damp_threw = false;
  try {
    (void)rgdesc::PullbackMetric::create(morse, rgdesc::SystemView::free(pos), {}, {}, true, -1.0);
  } catch (const rgdesc::Error &e) {
    damp_threw = (e.status() == RGDESC_ERR_INVALID_CONFIG);
  }
  require_cond(damp_threw, "negative damping throws RGDESC_ERR_INVALID_CONFIG", "morse");

  // InvDist
  const auto invdist = rgdesc::Plan::invdist();
  verify_second_order_and_metric(invdist, pos, {}, "invdist");

  // Steinhardt (smooth C2 q_l and Lechner-Dellago averaged qbar_l)
  const std::array<uint32_t, 2> l_vals = {4u, 6u};
  auto st_cfg = rgdesc_steinhardt_config_default();
  st_cfg.cutoff = 2.8;
  st_cfg.smoothing_kind = RGDESC_SMOOTHING_POLYNOMIAL_C2;
  st_cfg.smoothing_width = 1.0;
  st_cfg.aggregation = RGDESC_AGG_PER_ATOM;
  st_cfg.l_values = l_vals.data();
  st_cfg.n_l_values = l_vals.size();
  st_cfg.averaged_qbar = 0u;
  const auto st_ql = rgdesc::Plan::steinhardt(st_cfg);
  verify_second_order_and_metric(st_ql, pos, {}, "steinhardt_ql");

  st_cfg.averaged_qbar = 1u;
  const auto st_qbar = rgdesc::Plan::steinhardt(st_cfg);
  verify_second_order_and_metric(st_qbar, pos, {}, "steinhardt_qbar");
}

void test_structure() {
  /* A hexagonal close-packed crystal with the nearest distance 1 and two atoms in its cell. */
  const std::vector<double> pos = {
      0.0, 0.0, 0.0,
      0.0, std::sqrt(1.0 / 3.0), std::sqrt(2.0 / 3.0),
  };
  const std::array<double, 9> cell = {
      1.0, 0.0, 0.0,
      -0.5, std::sqrt(0.75), 0.0,
      0.0, 0.0, std::sqrt(8.0 / 3.0),
  };
  const auto crystal = rgdesc::SystemView::triclinic(pos, cell);

  const auto fixed = rgdesc::common_neighbor_analysis(crystal, 1.2);
  auto temporary = rgdesc::adaptive_common_neighbor_analysis(crystal);
  const rgdesc::CommonNeighbors adaptive = std::move(temporary);
  require_cond(!temporary && temporary.n_atoms() == 0u, "moved from", "structure");
  for (const auto *all : {&fixed, &adaptive}) {
    require_cond(static_cast<bool>(*all) && all->n_atoms() == 2u, "atoms", "structure");
    for (size_t i = 0; i < all->n_atoms(); ++i) {
      require_cond(all->classes()[i] == RGDESC_STRUCTURE_HCP, "class", "structure");
      const auto neighbors = all->neighbors(i);
      require_cond(neighbors.size() == 12u, "number of bonds", "structure");
      size_t in_line = 0;
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const auto shift = all->shift(i, k);
        double squared = 0.0;
        for (size_t xyz = 0; xyz < 3u; ++xyz) {
          double r = pos[3u * neighbors[k] + xyz] - pos[3u * i + xyz];
          for (size_t row = 0; row < 3u; ++row) {
            r += shift[row] * cell[3u * row + xyz];
          }
          squared += r * r;
        }
        require_cond(std::abs(squared - 1.0) < 1e-12, "length of a bond", "structure");
        const auto signature = all->signature(i, k);
        require_cond(signature[0] == 4u && signature[1] == 2u, "signature", "structure");
        in_line += signature[2] == 1u ? 1u : 0u;
      }
      require_cond(in_line == 6u, "six bonds of each kind", "structure");
    }
  }
  require_cond(std::abs(fixed.cutoffs()[1] - 1.2) < 1e-12, "one cutoff", "structure");
  const double between_shells = 0.5 * (1.0 + std::sqrt(2.0));
  require_cond(
      std::abs(adaptive.cutoffs()[1] - between_shells) < 1e-12, "cutoff of an atom", "structure");

  /* The neighbours of the two atoms are turned by 60 degrees about z against each other. */
  const auto matches = rgdesc::polyhedral_template_matching(crystal, 0.1);
  require_cond(matches.classes.size() == 2u, "number of matches", "structure");
  for (size_t i = 0; i < 2u; ++i) {
    const auto &q = matches.quaternions[i];
    require_cond(matches.classes[i] == RGDESC_STRUCTURE_HCP, "class of the template", "structure");
    require_cond(matches.rmsd[i] < 1e-12, "deviation", "structure");
    require_cond(
        std::abs(matches.nearest_distances[i] - 1.0) < 1e-12, "nearest distance", "structure");
    require_cond(std::abs(q[1]) < 1e-12 && std::abs(q[2]) < 1e-12, "axis", "structure");
    require_cond(
        std::abs(q[0] * q[0] + q[3] * q[3] - 1.0) < 1e-12, "unit quaternion", "structure");
  }
  const double cosines = matches.quaternions[0][0] + matches.quaternions[1][0];
  require_cond(std::abs(cosines - 1.0 - std::sqrt(0.75)) < 1e-12, "angles", "structure");

  /* Two triangles share an edge, and a square is far away from them. */
  const std::vector<double> planar = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.8, 0.0, -0.5, 0.8, 0.0,
      9.0, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 1.0, 0.0, 9.0, 1.0, 0.0,
  };
  const auto census = rgdesc::ring_census(rgdesc::SystemView::free(planar), 1.2);
  require_cond(census.counts == std::array<size_t, 3>{2u, 1u, 0u}, "rings", "structure");
  require_cond(census.atoms.size() == 8u, "atoms of the census", "structure");
  for (size_t i = 0; i < 8u; ++i) {
    const std::array<uint32_t, 3> of_triangles = {i % 2u == 0u ? 2u : 1u, 0u, 0u};
    const std::array<uint32_t, 3> of_square = {0u, 1u, 0u};
    require_cond(
        census.atoms[i] == (i < 4u ? of_triangles : of_square), "rings of an atom", "structure");
  }

  bool refused = false;
  try {
    (void)rgdesc::ring_census(crystal, 1.2);
  } catch (const rgdesc::Error &e) {
    refused = e.status() == RGDESC_ERR_INVALID_CONFIG;
  }
  require_cond(refused, "rings of a crystal", "structure");

  const auto nothing = rgdesc::SystemView::free({});
  require_cond(rgdesc::common_neighbor_analysis(nothing, 1.2).n_atoms() == 0u, "empty", "structure");
  require_cond(
      rgdesc::polyhedral_template_matching(nothing, 0.1).classes.empty(), "empty", "structure");
  require_cond(rgdesc::ring_census(nothing, 1.2).atoms.empty(), "empty", "structure");
}

void test_align_empty() {
  const double reference[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  const double mobile[] = {1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0};
  rgdesc_align_cloud_t ref{};
  ref.version.major = RGDESC_ABI_MAJOR;
  ref.version.minor = RGDESC_ABI_MINOR;
  ref.n_atoms = 3;
  ref.positions = reference;
  rgdesc_align_cloud_t mob = ref;
  mob.positions = mobile;
  const auto fit = rgdesc::align_fit(ref, mob);
  require_cond(rgdesc::align_apply(fit, {}).empty(), "empty apply", "align");
  require_cond(rgdesc::align_fit_batch(ref, {}).empty(), "empty batch", "align");
  require_cond(rgdesc::align_rmsd_matrix({}, 3, 0).empty(), "empty matrix", "align");
}

static bool names_motion(const rgdesc::Error &err) {
  const std::string text = err.what();
  return err.status() == RGDESC_ERR_INVALID_CONFIG &&
         text.find("Motion::TranslationOnly") != std::string::npos &&
         text.find("Motion::Rigid") != std::string::npos &&
         text.find("Periodic::Rotate") == std::string::npos;
}

static bool names_cell(const rgdesc::Error &err) {
  const std::string text = err.what();
  return err.status() == RGDESC_ERR_INVALID_CONFIG &&
         text.find("Periodic::Translate") != std::string::npos &&
         text.find("Periodic::Rotate") != std::string::npos &&
         text.find("Motion::TranslationOnly") == std::string::npos;
}

void test_align_contract() {
  const double triangle[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  rgdesc_align_cloud_t cloud{};
  cloud.version.major = RGDESC_ABI_MAJOR;
  cloud.version.minor = RGDESC_ABI_MINOR;
  cloud.n_atoms = 3;
  cloud.positions = triangle;
  rgdesc_align_fit_config_t bad = rgdesc_align_fit_config_default();
  bad.parity = 1u;
  bad.motion = 1u;

  bool refused = false;
  try {
    (void)rgdesc::align_fit(cloud, cloud, &bad);
  } catch (const rgdesc::Error &err) {
    refused = names_motion(err);
  }
  require_cond(refused, "fit wrapper", "align");

  refused = false;
  try {
    (void)rgdesc::align_fit_batch(cloud, {}, &bad);
  } catch (const rgdesc::Error &err) {
    refused = names_motion(err);
  }
  require_cond(refused, "empty batch", "align");

  rgdesc_align_cloud_t empty{};
  empty.version.major = RGDESC_ABI_MAJOR;
  empty.version.minor = RGDESC_ABI_MINOR;
  bool shape = false;
  try {
    (void)rgdesc::align_fit_batch(empty, {}, &bad);
  } catch (const rgdesc::Error &err) {
    shape = err.status() == RGDESC_ERR_DIM_MISMATCH;
  }
  require_cond(shape, "zero stride stays a dimension error", "align");

  const std::vector<double> frames(triangle, triangle + 9);
  const auto direct = rgdesc::align_rmsd_matrix(frames, 3, 1u, &bad);
  require_cond(direct.size() == 1 && direct[0] == 0.0, "direct matrix", "align");
  refused = false;
  try {
    (void)rgdesc::align_rmsd_matrix(frames, 3, 0u, &bad);
  } catch (const rgdesc::Error &err) {
    refused = names_motion(err);
  }
  require_cond(refused, "aligned matrix", "align");

  const double cell[] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
  cloud.cell = cell;
  cloud.periodic[0] = 1;
  rgdesc_align_fit_config_t periodic = rgdesc_align_fit_config_default();
  periodic.parity = 1u;
  refused = false;
  try {
    (void)rgdesc::align_fit(cloud, cloud, &periodic);
  } catch (const rgdesc::Error &err) {
    refused = names_cell(err);
  }
  require_cond(refused, "translate with a cell", "align");
}

}  // namespace

int main() {
  const auto ver = rgdesc::abi_version();
  assert(ver.major == RGDESC_ABI_MAJOR);
  assert(ver.minor == RGDESC_ABI_MINOR);

  test_soap_ace_pair_steinhardt();
  test_sparse_environments();
  test_periodic_and_config_parsers();
  test_pullback_and_active_atoms();
  test_second_order_and_pullback_metric();
  test_structure();
  test_align_empty();
  test_align_contract();

  std::cout << "cpp_api_test: ALL PASSED\n";
  return 0;
}
