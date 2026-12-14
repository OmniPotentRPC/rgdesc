/**
 * @file rgdesc.hpp
 * @brief Header-only C++20 RAII wrapper for `rgdesc`.
 *
 * Wraps the stable C ABI (`rgdesc.h`) with move-only RAII handles (`Plan`,
 * `DlpackTensor`), `std::span`-based zero-copy system views (`SystemView`),
 * typed exceptions (`Error`), and optional `Eigen::Map` helpers when
 * `<Eigen/Core>` (`EIGEN_CORE_H`) is included prior to this header.
 */
#ifndef RGDESC_HPP
#define RGDESC_HPP

#include "rgdesc.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rgdesc {

/** Exception thrown on any non-`RGDESC_OK` C ABI status. */
class Error : public std::runtime_error {
 public:
  Error(rgdesc_status_t status, const std::string &message)
      : std::runtime_error(message), status_(status) {}

  [[nodiscard]] rgdesc_status_t status() const noexcept { return status_; }

 private:
  rgdesc_status_t status_;
};

namespace detail {

inline void check(rgdesc_status_t st, const char *context = nullptr) {
  if (st == RGDESC_OK) {
    return;
  }
  const char *msg = rgdesc_last_error();
  std::string text;
  if (context != nullptr) {
    text.append(context);
    text.append(": ");
  }
  if (msg != nullptr && msg[0] != '\0') {
    text.append(msg);
  } else {
    text.append("rgdesc error code ");
    text.append(std::to_string(static_cast<int>(st)));
  }
  throw Error(st, text);
}

struct PlanDeleter {
  void operator()(rgdesc_plan_t *p) const noexcept {
    rgdesc_plan_destroy(p);
  }
};

}  // namespace detail

/** Query the compiled C ABI version. */
[[nodiscard]] inline rgdesc_version_t abi_version() noexcept {
  return rgdesc_abi_version();
}

/** RAII owning handle for a `DLManagedTensor` produced by `rgdesc_eval_dlpack`. */
class DlpackTensor {
 public:
  DlpackTensor() noexcept = default;
  explicit DlpackTensor(DLManagedTensor *ptr) noexcept : ptr_(ptr) {}

  DlpackTensor(const DlpackTensor &) = delete;
  DlpackTensor &operator=(const DlpackTensor &) = delete;

  DlpackTensor(DlpackTensor &&other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
  DlpackTensor &operator=(DlpackTensor &&other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
    }
    return *this;
  }

  ~DlpackTensor() noexcept { reset(); }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      if (ptr_->deleter != nullptr) {
        ptr_->deleter(ptr_);
      }
      ptr_ = nullptr;
    }
  }

  [[nodiscard]] DLManagedTensor *raw() const noexcept { return ptr_; }
  [[nodiscard]] DLManagedTensor *release() noexcept {
    return std::exchange(ptr_, nullptr);
  }
  [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

  [[nodiscard]] int32_t ndim() const noexcept {
    return ptr_ != nullptr ? ptr_->dl_tensor.ndim : 0;
  }

  [[nodiscard]] std::span<const int64_t> shape() const noexcept {
    if (ptr_ == nullptr || ptr_->dl_tensor.shape == nullptr || ptr_->dl_tensor.ndim <= 0) {
      return {};
    }
    return {ptr_->dl_tensor.shape, static_cast<size_t>(ptr_->dl_tensor.ndim)};
  }

  [[nodiscard]] size_t size() const noexcept {
    const auto s = shape();
    if (s.empty()) {
      return 0;
    }
    size_t total = 1;
    for (int64_t ext : s) {
      if (ext <= 0) {
        return 0;
      }
      total *= static_cast<size_t>(ext);
    }
    return total;
  }

  [[nodiscard]] const double *data() const noexcept {
    if (ptr_ == nullptr) {
      return nullptr;
    }
    return static_cast<const double *>(ptr_->dl_tensor.data);
  }

  [[nodiscard]] std::span<const double> span() const noexcept {
    const double *p = data();
    const size_t n = size();
    if (p == nullptr || n == 0) {
      return {};
    }
    return {p, n};
  }

 private:
  DLManagedTensor *ptr_ = nullptr;
};

/** Non-owning C++20 view of an atomistic system configuration. */
struct SystemView {
  std::span<const double> positions{};
  std::span<const uint32_t> atomic_numbers{};
  std::span<const uint8_t> moving_mask{};
  rgdesc_cell_kind_t cell_kind = RGDESC_CELL_FREE;
  std::array<double, 9> cell{};
  std::array<uint8_t, 3> periodic{0, 0, 0};

  [[nodiscard]] static SystemView free(
      std::span<const double> positions,
      std::span<const uint32_t> atomic_numbers = {},
      std::span<const uint8_t> moving_mask = {}) noexcept {
    SystemView view;
    view.positions = positions;
    view.atomic_numbers = atomic_numbers;
    view.moving_mask = moving_mask;
    view.cell_kind = RGDESC_CELL_FREE;
    return view;
  }

  [[nodiscard]] static SystemView orthorhombic(
      std::span<const double> positions,
      std::array<double, 3> lengths,
      std::array<bool, 3> pbc = {true, true, true},
      std::span<const uint32_t> atomic_numbers = {},
      std::span<const uint8_t> moving_mask = {}) noexcept {
    SystemView view = free(positions, atomic_numbers, moving_mask);
    view.cell_kind = RGDESC_CELL_ORTHO;
    view.cell = {lengths[0], 0.0, 0.0, 0.0, lengths[1], 0.0, 0.0, 0.0, lengths[2]};
    view.periodic = {
        static_cast<uint8_t>(pbc[0] ? 1u : 0u),
        static_cast<uint8_t>(pbc[1] ? 1u : 0u),
        static_cast<uint8_t>(pbc[2] ? 1u : 0u),
    };
    return view;
  }

  [[nodiscard]] static SystemView triclinic(
      std::span<const double> positions,
      std::array<double, 9> cell_row_major,
      std::array<bool, 3> pbc = {true, true, true},
      std::span<const uint32_t> atomic_numbers = {},
      std::span<const uint8_t> moving_mask = {}) noexcept {
    SystemView view = free(positions, atomic_numbers, moving_mask);
    view.cell_kind = RGDESC_CELL_TRICLINIC;
    view.cell = cell_row_major;
    view.periodic = {
        static_cast<uint8_t>(pbc[0] ? 1u : 0u),
        static_cast<uint8_t>(pbc[1] ? 1u : 0u),
        static_cast<uint8_t>(pbc[2] ? 1u : 0u),
    };
    return view;
  }

  [[nodiscard]] size_t n_atoms() const noexcept { return positions.size() / 3u; }

  [[nodiscard]] size_t n_moving() const noexcept {
    if (moving_mask.empty()) {
      return n_atoms();
    }
    size_t count = 0;
    for (uint8_t m : moving_mask) {
      if (m != 0u) {
        ++count;
      }
    }
    return count;
  }

  [[nodiscard]] rgdesc_system_t to_c() const {
    if (positions.size() % 3u != 0u) {
      throw Error(
          RGDESC_ERR_INVALID_GEOMETRY,
          "SystemView: positions length must be a multiple of 3");
    }
    const size_t n = n_atoms();
    if (!atomic_numbers.empty() && atomic_numbers.size() != n) {
      throw Error(
          RGDESC_ERR_DIM_MISMATCH,
          "SystemView: atomic_numbers length does not match n_atoms");
    }
    if (!moving_mask.empty() && moving_mask.size() != n) {
      throw Error(
          RGDESC_ERR_DIM_MISMATCH,
          "SystemView: moving_mask length does not match n_atoms");
    }
    rgdesc_system_t sys = rgdesc_system_default();
    sys.n_atoms = n;
    sys.positions = positions.empty() ? nullptr : positions.data();
    sys.atomic_numbers = atomic_numbers.empty() ? nullptr : atomic_numbers.data();
    sys.moving_mask = moving_mask.empty() ? nullptr : moving_mask.data();
    sys.cell_kind = cell_kind;
    for (size_t i = 0; i < 9u; ++i) {
      sys.cell[i] = cell[i];
    }
    for (size_t i = 0; i < 3u; ++i) {
      sys.periodic[i] = periodic[i];
    }
    return sys;
  }
};

/** Result of evaluating both descriptor values and dense row-major Jacobian `[dim, n_dof]`. */
struct EvalResult {
  std::vector<double> values;
  std::vector<double> jacobian;
  size_t dim = 0;
  size_t n_dof = 0;

  [[nodiscard]] double jac(size_t row, size_t col) const noexcept {
    return jacobian[row * n_dof + col];
  }
};

/** Result of a constrained weighted Tikhonov Jacobian pullback. */
struct PullbackResult {
  std::vector<double> step;
  double residual = 0.0;
  bool clipped = false;
};

/** Result of active-atom outlier detection. */
struct ActiveAtomsResult {
  std::vector<uint8_t> mask;
  std::vector<double> scores;
};

/** Move-only RAII descriptor evaluation plan. */
class Plan {
 public:
  Plan() noexcept = default;
  explicit Plan(rgdesc_plan_t *raw) noexcept : handle_(raw) {}

  [[nodiscard]] static Plan soap(
      const rgdesc_soap_config_t &cfg = rgdesc_soap_config_default()) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(rgdesc_plan_create_soap(&cfg, &raw), "rgdesc_plan_create_soap");
    return Plan(raw);
  }

  [[nodiscard]] static Plan ace(
      const rgdesc_ace_config_t &cfg = rgdesc_ace_config_default()) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(rgdesc_plan_create_ace(&cfg, &raw), "rgdesc_plan_create_ace");
    return Plan(raw);
  }

  [[nodiscard]] static Plan invdist(
      const rgdesc_pair_config_t &cfg = rgdesc_pair_config_default()) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(rgdesc_plan_create_invdist(&cfg, &raw), "rgdesc_plan_create_invdist");
    return Plan(raw);
  }

  [[nodiscard]] static Plan morse(
      const rgdesc_pair_config_t &cfg = rgdesc_pair_config_default()) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(rgdesc_plan_create_morse(&cfg, &raw), "rgdesc_plan_create_morse");
    return Plan(raw);
  }

  [[nodiscard]] static Plan steinhardt(const rgdesc_steinhardt_config_t &cfg) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(
        rgdesc_plan_create_steinhardt(&cfg, &raw),
        "rgdesc_plan_create_steinhardt");
    return Plan(raw);
  }

  [[nodiscard]] static Plan from_capnp(std::span<const uint8_t> capnp_bytes) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(
        rgdesc_plan_from_capnp(
            capnp_bytes.empty() ? nullptr : capnp_bytes.data(),
            capnp_bytes.size(),
            &raw),
        "rgdesc_plan_from_capnp");
    return Plan(raw);
  }

  [[nodiscard]] static std::vector<uint8_t> soap_config_to_capnp(
      const rgdesc_soap_config_t &cfg) {
    size_t len = 0;
    detail::check(
        rgdesc_soap_config_to_capnp(&cfg, nullptr, 0, &len),
        "rgdesc_soap_config_to_capnp");
    std::vector<uint8_t> buf(len);
    detail::check(
        rgdesc_soap_config_to_capnp(&cfg, buf.data(), buf.size(), &len),
        "rgdesc_soap_config_to_capnp");
    buf.resize(len);
    return buf;
  }

  [[nodiscard]] rgdesc_plan_t *raw() const noexcept { return handle_.get(); }
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

  [[nodiscard]] size_t dim(const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    size_t d = 0;
    detail::check(rgdesc_plan_dim(handle_.get(), &c_sys, &d), "rgdesc_plan_dim");
    return d;
  }

  [[nodiscard]] std::string digest_hex() const {
    char buf[65] = {};
    detail::check(rgdesc_plan_digest_hex(handle_.get(), buf), "rgdesc_plan_digest_hex");
    return std::string(buf);
  }

  [[nodiscard]] std::vector<double> eval(const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    size_t d = 0;
    detail::check(rgdesc_plan_dim(handle_.get(), &c_sys, &d), "rgdesc_plan_dim");
    std::vector<double> out(d, 0.0);
    detail::check(
        rgdesc_eval(handle_.get(), &c_sys, out.empty() ? nullptr : out.data(), d),
        "rgdesc_eval");
    return out;
  }

  void eval_into(const SystemView &sys, std::span<double> out) const {
    const rgdesc_system_t c_sys = sys.to_c();
    detail::check(
        rgdesc_eval(handle_.get(), &c_sys, out.empty() ? nullptr : out.data(), out.size()),
        "rgdesc_eval");
  }

  [[nodiscard]] EvalResult eval_with_jacobian(const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    size_t d = 0;
    detail::check(rgdesc_plan_dim(handle_.get(), &c_sys, &d), "rgdesc_plan_dim");
    const size_t n_dof = 3u * sys.n_moving();
    EvalResult res;
    res.dim = d;
    res.n_dof = n_dof;
    res.values.assign(d, 0.0);
    res.jacobian.assign(d * n_dof, 0.0);
    detail::check(
        rgdesc_eval_jacobian(
            handle_.get(),
            &c_sys,
            res.values.empty() ? nullptr : res.values.data(),
            res.values.size(),
            res.jacobian.empty() ? nullptr : res.jacobian.data(),
            res.jacobian.size()),
        "rgdesc_eval_jacobian");
    return res;
  }

  [[nodiscard]] std::vector<double> jvp(
      const SystemView &sys,
      std::span<const double> v_cart) const {
    const rgdesc_system_t c_sys = sys.to_c();
    size_t d = 0;
    detail::check(rgdesc_plan_dim(handle_.get(), &c_sys, &d), "rgdesc_plan_dim");
    std::vector<double> out(d, 0.0);
    detail::check(
        rgdesc_jvp(
            handle_.get(),
            &c_sys,
            v_cart.empty() ? nullptr : v_cart.data(),
            v_cart.size(),
            out.empty() ? nullptr : out.data(),
            out.size()),
        "rgdesc_jvp");
    return out;
  }

  [[nodiscard]] std::vector<double> vjp(
      const SystemView &sys,
      std::span<const double> u_desc) const {
    const rgdesc_system_t c_sys = sys.to_c();
    const size_t n_dof = 3u * sys.n_moving();
    std::vector<double> out(n_dof, 0.0);
    detail::check(
        rgdesc_vjp(
            handle_.get(),
            &c_sys,
            u_desc.empty() ? nullptr : u_desc.data(),
            u_desc.size(),
            out.empty() ? nullptr : out.data(),
            out.size()),
        "rgdesc_vjp");
    return out;
  }

  [[nodiscard]] DlpackTensor eval_dlpack(const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    DLManagedTensor *tensor = nullptr;
    detail::check(
        rgdesc_eval_dlpack(handle_.get(), &c_sys, &tensor),
        "rgdesc_eval_dlpack");
    return DlpackTensor(tensor);
  }

 private:
  std::unique_ptr<rgdesc_plan_t, detail::PlanDeleter> handle_;
};

/** Solve constrained weighted Tikhonov Jacobian pullback. */
[[nodiscard]] inline PullbackResult pullback(
    std::span<const double> jacobian,
    size_t d,
    size_t n_dof,
    std::span<const double> desired,
    std::span<const double> weights = {},
    std::span<const uint8_t> frozen_mask = {},
    bool remove_translation = false,
    const rgdesc_pullback_config_t &cfg = rgdesc_pullback_config_default()) {
  if (jacobian.size() != d * n_dof) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "pullback: jacobian size != d * n_dof");
  }
  if (desired.size() != d) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "pullback: desired size != d");
  }
  if (!weights.empty() && weights.size() != d) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "pullback: weights size != d");
  }
  if (!frozen_mask.empty() && frozen_mask.size() != n_dof) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "pullback: frozen_mask size != n_dof");
  }

  PullbackResult res;
  res.step.assign(n_dof, 0.0);
  uint8_t clipped_u8 = 0u;
  detail::check(
      rgdesc_pullback(
          jacobian.empty() ? nullptr : jacobian.data(),
          d,
          n_dof,
          desired.empty() ? nullptr : desired.data(),
          weights.empty() ? nullptr : weights.data(),
          frozen_mask.empty() ? nullptr : frozen_mask.data(),
          static_cast<uint8_t>(remove_translation ? 1u : 0u),
          &cfg,
          res.step.empty() ? nullptr : res.step.data(),
          &res.residual,
          &clipped_u8),
      "rgdesc_pullback");
  res.clipped = (clipped_u8 != 0u);
  return res;
}

/** Detect active atoms comparing two configurations `per_atom_a` and `per_atom_b` (or single-frame if `per_atom_b` is empty). */
[[nodiscard]] inline ActiveAtomsResult active_atoms(
    std::span<const double> per_atom_a,
    std::span<const double> per_atom_b,
    size_t n_atoms,
    size_t d_atom,
    double k_sigma = 3.0) {
  if (per_atom_a.size() != n_atoms * d_atom) {
    throw Error(
        RGDESC_ERR_DIM_MISMATCH,
        "active_atoms: per_atom_a size != n_atoms * d_atom");
  }
  if (!per_atom_b.empty() && per_atom_b.size() != n_atoms * d_atom) {
    throw Error(
        RGDESC_ERR_DIM_MISMATCH,
        "active_atoms: per_atom_b size != n_atoms * d_atom");
  }

  ActiveAtomsResult res;
  res.mask.assign(n_atoms, 0u);
  res.scores.assign(n_atoms, 0.0);
  detail::check(
      rgdesc_active_atoms(
          per_atom_a.empty() ? nullptr : per_atom_a.data(),
          per_atom_b.empty() ? nullptr : per_atom_b.data(),
          n_atoms,
          d_atom,
          k_sigma,
          res.mask.empty() ? nullptr : res.mask.data(),
          res.scores.empty() ? nullptr : res.scores.data()),
      "rgdesc_active_atoms");
  return res;
}

/** Detect active atoms within a single configuration `per_atom` (`[n_atoms, d_atom]`). */
[[nodiscard]] inline ActiveAtomsResult active_atoms(
    std::span<const double> per_atom,
    size_t n_atoms,
    size_t d_atom,
    double k_sigma = 3.0) {
  return active_atoms(per_atom, {}, n_atoms, d_atom, k_sigma);
}

#ifdef EIGEN_CORE_H
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/** Zero-copy `Eigen::Map` view over a descriptor vector. */
[[nodiscard]] inline Eigen::Map<const Eigen::VectorXd> as_eigen_vector(
    const std::vector<double> &v) noexcept {
  return Eigen::Map<const Eigen::VectorXd>(
      v.data(), static_cast<Eigen::Index>(v.size()));
}

/** Zero-copy row-major `Eigen::Map` view over an `EvalResult` Jacobian `[dim, n_dof]`. */
[[nodiscard]] inline Eigen::Map<const RowMajorMatrixXd> as_eigen_jacobian(
    const EvalResult &res) noexcept {
  return Eigen::Map<const RowMajorMatrixXd>(
      res.jacobian.data(),
      static_cast<Eigen::Index>(res.dim),
      static_cast<Eigen::Index>(res.n_dof));
}

/** Zero-copy `Eigen::Map` view over a `PullbackResult` Cartesian step. */
[[nodiscard]] inline Eigen::Map<const Eigen::VectorXd> as_eigen_step(
    const PullbackResult &res) noexcept {
  return Eigen::Map<const Eigen::VectorXd>(
      res.step.data(), static_cast<Eigen::Index>(res.step.size()));
}

/** Construct a free-space `SystemView` directly from an `N x 3` row-major Eigen matrix. */
[[nodiscard]] inline SystemView system_from_eigen(
    const Eigen::Ref<const RowMajorMatrixXd> &positions_nx3,
    std::span<const uint32_t> atomic_numbers = {},
    std::span<const uint8_t> moving_mask = {}) {
  if (positions_nx3.cols() != 3) {
    throw Error(
        RGDESC_ERR_INVALID_GEOMETRY,
        "system_from_eigen: expected an N x 3 row-major matrix");
  }
  return SystemView::free(
      std::span<const double>(
          positions_nx3.data(),
          static_cast<size_t>(positions_nx3.size())),
      atomic_numbers,
      moving_mask);
}
#endif  // EIGEN_CORE_H

}  // namespace rgdesc

#endif /* RGDESC_HPP */
