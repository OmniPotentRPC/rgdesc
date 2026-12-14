#include "rgdesc.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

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

}  // namespace

int main() {
  const auto ver = rgdesc::abi_version();
  assert(ver.major == RGDESC_ABI_MAJOR);
  assert(ver.minor == RGDESC_ABI_MINOR);

  test_soap_ace_pair_steinhardt();
  test_periodic_and_config_parsers();
  test_pullback_and_active_atoms();

  std::cout << "cpp_api_test: ALL PASSED\n";
  return 0;
}
