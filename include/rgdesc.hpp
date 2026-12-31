/**
 * @file rgdesc.hpp
 * @brief Header-only C++20 RAII wrapper for `rgdesc`.
 *
 * Wraps the stable C ABI (`rgdesc.h`) with move-only RAII handles (`Plan`, `PullbackMetric`,
 * `SparseEnvironments`, `CommonNeighbors`, `DlpackTensor`), `std::span`-based zero-copy system views
 * (`SystemView`), typed exceptions (`Error`), and optional `Eigen::Map`
 * helpers when `<Eigen/Core>` is included prior to this header.
 */
#ifndef RGDESC_HPP
#define RGDESC_HPP

#include "rgdesc.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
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

struct PullbackMetricDeleter {
  void operator()(rgdesc_pullback_metric_t *m) const noexcept {
    rgdesc_pullback_metric_free(m);
  }
};

struct SparseDeleter {
  void operator()(rgdesc_sparse_t *s) const noexcept { rgdesc_sparse_free(s); }
};

struct CnaDeleter {
  void operator()(rgdesc_cna_t *c) const noexcept { rgdesc_cna_free(c); }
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

/**
 * Features of every atom with their derivatives in sparse blocks, from `Plan::eval_sparse`.
 *
 * `derivative(c, k, xyz)` is the derivative of `features(c)` with respect to coordinate
 * `xyz` of the moving atom `support(c)[k]`; atoms that are not in `support(c)` do not change
 * `features(c)`. The spans point into this object, and indices are not checked.
 */
class SparseEnvironments {
 public:
  SparseEnvironments() noexcept = default;
  explicit SparseEnvironments(rgdesc_sparse_t *raw) noexcept : handle_(raw) {}

  [[nodiscard]] const rgdesc_sparse_t *raw() const noexcept { return handle_.get(); }
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

  /** Number of centres, one for each atom. */
  [[nodiscard]] size_t n_centers() const noexcept {
    return handle_ ? handle_->n_centers : 0u;
  }

  /** Number of features of one centre. */
  [[nodiscard]] size_t d_atom() const noexcept { return handle_ ? handle_->d_atom : 0u; }

  /** Index of the atom at centre `c`. */
  [[nodiscard]] size_t center_index(size_t c) const noexcept {
    return handle_->center_indices[c];
  }

  /** Atomic number of centre `c` (`0` for a system without species). */
  [[nodiscard]] uint32_t center_species(size_t c) const noexcept {
    return handle_->center_species[c];
  }

  /** Features of centre `c`. */
  [[nodiscard]] std::span<const double> features(size_t c) const noexcept {
    return {handle_->features + c * handle_->d_atom, handle_->d_atom};
  }

  /** Indices among the moving atoms of the atoms that change `features(c)`, ascending. */
  [[nodiscard]] std::span<const size_t> support(size_t c) const noexcept {
    const size_t begin = handle_->support_offsets[c];
    return {handle_->support + begin, handle_->support_offsets[c + 1u] - begin};
  }

  /** Derivative of `features(c)` with respect to coordinate `xyz` of atom `support(c)[k]`. */
  [[nodiscard]] std::span<const double> derivative(size_t c, size_t k, size_t xyz) const noexcept {
    const size_t block = handle_->support_offsets[c] + k;
    return {handle_->blocks + (3u * block + xyz) * handle_->d_atom, handle_->d_atom};
  }

 private:
  std::unique_ptr<rgdesc_sparse_t, detail::SparseDeleter> handle_;
};

/**
 * Structural class of every atom from the bonds around it, and these bonds, from
 * `common_neighbor_analysis` or `adaptive_common_neighbor_analysis`.
 *
 * Bond `k` of atom `i` goes to the image of atom `neighbors(i)[k]` that is displaced by
 * `shift(i, k)` in units of the lattice vectors. The bonds of an atom are listed nearest first.
 * With one cutoff for all atoms every bond is listed at both of its atoms. With a cutoff for
 * every atom the bonds go to its 12 or 14 nearest neighbours, and these can have nearer ones and
 * no bond to it. The spans point into this object, and indices are not checked.
 */
class CommonNeighbors {
 public:
  CommonNeighbors() noexcept = default;
  explicit CommonNeighbors(rgdesc_cna_t *raw) noexcept : handle_(raw) {}

  [[nodiscard]] const rgdesc_cna_t *raw() const noexcept { return handle_.get(); }
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

  /** Number of atoms. */
  [[nodiscard]] size_t n_atoms() const noexcept { return handle_ ? handle_->n_atoms : 0u; }

  /** Class of every atom, a value of `rgdesc_structure_class_t`. */
  [[nodiscard]] std::span<const uint32_t> classes() const noexcept {
    return {handle_->classes, handle_->n_atoms};
  }

  /** Distance below which two atoms around each atom are bonded. */
  [[nodiscard]] std::span<const double> cutoffs() const noexcept {
    return {handle_->cutoffs, handle_->n_atoms};
  }

  /** Atoms at the other ends of the bonds of atom `i`. */
  [[nodiscard]] std::span<const size_t> neighbors(size_t i) const noexcept {
    const size_t begin = handle_->offsets[i];
    return {handle_->neighbors + begin, handle_->offsets[i + 1u] - begin};
  }

  /** Lattice shift of the image at the other end of bond `k` of atom `i`. */
  [[nodiscard]] std::span<const int32_t, 3> shift(size_t i, size_t k) const noexcept {
    return std::span<const int32_t, 3>(handle_->shifts + 3u * (handle_->offsets[i] + k), 3u);
  }

  /**
   * Signature of bond `k` of atom `i`: the common neighbours of its two atoms, the bonds between
   * these, and the bonds in the longest chain of them (0 for more than 12 bonds).
   */
  [[nodiscard]] std::span<const uint8_t, 3> signature(size_t i, size_t k) const noexcept {
    return std::span<const uint8_t, 3>(handle_->signatures + 3u * (handle_->offsets[i] + k), 3u);
  }

 private:
  std::unique_ptr<rgdesc_cna_t, detail::CnaDeleter> handle_;
};

/** Closest ideal structure of every atom, from `polyhedral_template_matching`. */
struct TemplateMatches {
  /** Class of every atom, a value of `rgdesc_structure_class_t`. */
  std::vector<uint32_t> classes;
  /** Deviation from the template in units of the mean distance of the neighbours in it. */
  std::vector<double> rmsd;
  /** Unit quaternion `w, x, y, z` of the rotation from the template to the atoms. */
  std::vector<std::array<double, 4>> quaternions;
  /** Distance of the nearest neighbours in the scaled template. */
  std::vector<double> nearest_distances;
};

/** Triangles, squares and pentagons of bonded atoms, from `ring_census`. */
struct RingCensus {
  /** Their numbers in the whole system. */
  std::array<size_t, 3> counts{};
  /** Numbers of those that go through every atom. */
  std::vector<std::array<uint32_t, 3>> atoms;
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

/** Result of an exact second-order geodesic retraction `R_x^{(2)}(v)`. */
struct GeodesicRetractResult {
  std::vector<double> step;
  double kappa_normal = 0.0;
  double acceleration_ratio = 0.0;
};

/** Result of parameter-free directional normal curvature diagnostics along `v`. */
struct NormalCurvatureResult {
  double kappa_normal = 0.0;
  double curvature_radius = 0.0;
  double acceleration_ratio = 0.0;
};

/** Result of exact intrinsic Riemannian sectional curvature via the Gauss equation. */
struct SectionalCurvatureResult {
  double sectional_curvature = 0.0;
  double riemann_uvvu = 0.0;
  double area_sq = 0.0;
};

/** Result of parameter-free curvature-adaptive second-order geodesic retraction. */
struct CurvatureAdaptiveRetractionResult {
  std::vector<double> step;
  double step_scale = 1.0;
  bool clipped = false;
  double kappa_normal = 0.0;
  double curvature_radius = 0.0;
};

/** Result of exact intrinsic directional Ricci curvature via the contracted Gauss equation. */
struct RicciCurvatureResult {
  double ricci_uu = 0.0;
  double normalized_ricci = 0.0;
  double mean_curvature_norm = 0.0;
};

/** Result of exact intrinsic Riemannian scalar curvature via the Gauss equation. */
struct ScalarCurvatureResult {
  double scalar_curvature = 0.0;
  double mean_curvature_norm = 0.0;
  double frobenius_ii_sq = 0.0;
  double mean_sectional_curvature = 0.0;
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

  [[nodiscard]] static Plan pair_angular_chiral(
      const rgdesc_pair_angular_chiral_config_t &cfg =
          rgdesc_pair_angular_chiral_config_default()) {
    rgdesc_plan_t *raw = nullptr;
    detail::check(
        rgdesc_plan_create_pair_angular_chiral(&cfg, &raw),
        "rgdesc_plan_create_pair_angular_chiral");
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

  /**
   * Evaluate the features of every atom and their derivatives with respect to the moving
   * atoms within the cutoff. SOAP plans implement it; every other plan throws.
   */
  [[nodiscard]] SparseEnvironments eval_sparse(const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    rgdesc_sparse_t *raw = nullptr;
    detail::check(rgdesc_eval_sparse(handle_.get(), &c_sys, &raw), "rgdesc_eval_sparse");
    return SparseEnvironments(raw);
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

  /** Return `true` if this plan supports exact analytic second-order derivatives. */
  [[nodiscard]] bool supports_second_order() const noexcept {
    return rgdesc_supports_second_order(handle_.get()) != 0;
  }

  /** Evaluate the exact analytic second directional derivative `D^2 p(x)[u, v]`. */
  [[nodiscard]] std::vector<double> directional_second_derivative(
      const SystemView &sys,
      std::span<const double> u,
      std::span<const double> v) const {
    if (u.size() != v.size()) {
      throw Error(
          RGDESC_ERR_DIM_MISMATCH,
          "directional_second_derivative: u and v lengths differ");
    }
    const rgdesc_system_t c_sys = sys.to_c();
    size_t d = 0;
    detail::check(rgdesc_plan_dim(handle_.get(), &c_sys, &d), "rgdesc_plan_dim");
    std::vector<double> out(d, 0.0);
    detail::check(
        rgdesc_directional_second_derivative(
            handle_.get(),
            &c_sys,
            u.empty() ? nullptr : u.data(),
            v.empty() ? nullptr : v.data(),
            u.size(),
            out.empty() ? nullptr : out.data(),
            out.size()),
        "rgdesc_directional_second_derivative");
    return out;
  }

  /** Evaluate the exact analytic weighted Hessian-vector product `(D_v J(x))^T w`. */
  [[nodiscard]] std::vector<double> weighted_hessian_vec(
      const SystemView &sys,
      std::span<const double> w,
      std::span<const double> v) const {
    const rgdesc_system_t c_sys = sys.to_c();
    const size_t n_dof = 3u * sys.n_moving();
    std::vector<double> out(n_dof, 0.0);
    detail::check(
        rgdesc_weighted_hessian_vec(
            handle_.get(),
            &c_sys,
            w.empty() ? nullptr : w.data(),
            w.size(),
            v.empty() ? nullptr : v.data(),
            v.size(),
            out.empty() ? nullptr : out.data(),
            out.size()),
        "rgdesc_weighted_hessian_vec");
    return out;
  }

 private:
  std::unique_ptr<rgdesc_plan_t, detail::PlanDeleter> handle_;
};

/** Move-only RAII pre-factored constrained Riemannian pullback metric `G_lambda`. */
class PullbackMetric {
 public:
  PullbackMetric() noexcept = default;
  explicit PullbackMetric(rgdesc_pullback_metric_t *raw) noexcept : handle_(raw) {}

  /**
   * Pre-factor `G_lambda = J_Z^T W J_Z + lambda I_k` at configuration `sys`.
   *
   * Pass `damping == 0.0` (default) to select parameter-free closed-form OAS.
   */
  [[nodiscard]] static PullbackMetric create(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> weights = {},
      std::span<const uint8_t> frozen_mask = {},
      bool remove_translation = false,
      double damping = 0.0) {
    const rgdesc_system_t c_sys = sys.to_c();
    rgdesc_status_t st = RGDESC_OK;
    rgdesc_pullback_metric_t *raw = rgdesc_pullback_metric_create(
        plan.raw(),
        &c_sys,
        weights.empty() ? nullptr : weights.data(),
        weights.size(),
        frozen_mask.empty() ? nullptr : frozen_mask.data(),
        frozen_mask.size(),
        static_cast<uint8_t>(remove_translation ? 1u : 0u),
        damping,
        &st);
    detail::check(st, "rgdesc_pullback_metric_create");
    return PullbackMetric(raw);
  }

  [[nodiscard]] rgdesc_pullback_metric_t *raw() const noexcept { return handle_.get(); }
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(handle_); }

  [[nodiscard]] double eff_damping() const noexcept {
    return rgdesc_pullback_metric_eff_damping(handle_.get());
  }

  [[nodiscard]] std::optional<double> oas_rho() const noexcept {
    const double rho = rgdesc_pullback_metric_oas_rho(handle_.get());
    if (std::isnan(rho)) {
      return std::nullopt;
    }
    return rho;
  }

  [[nodiscard]] double trace_gram() const noexcept {
    return rgdesc_pullback_metric_trace_gram(handle_.get());
  }

  [[nodiscard]] size_t free_dim() const noexcept {
    return rgdesc_pullback_metric_free_dim(handle_.get());
  }

  [[nodiscard]] size_t n_dof() const noexcept {
    return rgdesc_pullback_metric_n_dof(handle_.get());
  }

  [[nodiscard]] double metric_inner(
      std::span<const double> u,
      std::span<const double> v) const {
    if (u.size() != v.size()) {
      throw Error(RGDESC_ERR_DIM_MISMATCH, "metric_inner: u and v lengths differ");
    }
    double out = 0.0;
    detail::check(
        rgdesc_pullback_metric_inner(
            handle_.get(),
            u.empty() ? nullptr : u.data(),
            v.empty() ? nullptr : v.data(),
            u.size(),
            &out),
        "rgdesc_pullback_metric_inner");
    return out;
  }

  [[nodiscard]] double metric_norm(std::span<const double> v) const {
    double out = 0.0;
    detail::check(
        rgdesc_pullback_metric_norm(
            handle_.get(),
            v.empty() ? nullptr : v.data(),
            v.size(),
            &out),
        "rgdesc_pullback_metric_norm");
    return out;
  }

  [[nodiscard]] std::vector<double> riemannian_gradient(
      std::span<const double> euc_grad) const {
    std::vector<double> out(n_dof(), 0.0);
    detail::check(
        rgdesc_pullback_metric_riemannian_gradient(
            handle_.get(),
            euc_grad.empty() ? nullptr : euc_grad.data(),
            euc_grad.size(),
            out.empty() ? nullptr : out.data()),
        "rgdesc_pullback_metric_riemannian_gradient");
    return out;
  }

  [[nodiscard]] std::vector<double> christoffel(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> u,
      std::span<const double> v) const {
    if (u.size() != v.size()) {
      throw Error(RGDESC_ERR_DIM_MISMATCH, "christoffel: u and v lengths differ");
    }
    const rgdesc_system_t c_sys = sys.to_c();
    std::vector<double> out(n_dof(), 0.0);
    detail::check(
        rgdesc_pullback_metric_christoffel(
            handle_.get(),
            plan.raw(),
            &c_sys,
            u.empty() ? nullptr : u.data(),
            v.empty() ? nullptr : v.data(),
            u.size(),
            out.empty() ? nullptr : out.data()),
        "rgdesc_pullback_metric_christoffel");
    return out;
  }

  [[nodiscard]] GeodesicRetractResult geodesic_retract(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> v) const {
    const rgdesc_system_t c_sys = sys.to_c();
    GeodesicRetractResult res;
    res.step.assign(n_dof(), 0.0);
    detail::check(
        rgdesc_pullback_metric_geodesic_retract(
            handle_.get(),
            plan.raw(),
            &c_sys,
            v.empty() ? nullptr : v.data(),
            v.size(),
            res.step.empty() ? nullptr : res.step.data(),
            &res.kappa_normal,
            &res.acceleration_ratio),
        "rgdesc_pullback_metric_geodesic_retract");
    return res;
  }

  [[nodiscard]] std::vector<double> parallel_transport(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> v,
      std::span<const double> w) const {
    if (v.size() != w.size()) {
      throw Error(RGDESC_ERR_DIM_MISMATCH, "parallel_transport: v and w lengths differ");
    }
    const rgdesc_system_t c_sys = sys.to_c();
    std::vector<double> out(n_dof(), 0.0);
    detail::check(
        rgdesc_pullback_metric_parallel_transport(
            handle_.get(),
            plan.raw(),
            &c_sys,
            v.empty() ? nullptr : v.data(),
            w.empty() ? nullptr : w.data(),
            v.size(),
            out.empty() ? nullptr : out.data()),
        "rgdesc_pullback_metric_parallel_transport");
    return out;
  }

  [[nodiscard]] std::vector<double> riemannian_hvp(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> euc_grad,
      std::span<const double> euc_hvp,
      std::span<const double> v) const {
    if (euc_grad.size() != v.size() || euc_hvp.size() != v.size()) {
      throw Error(
          RGDESC_ERR_DIM_MISMATCH,
          "riemannian_hvp: euc_grad, euc_hvp, and v lengths must match");
    }
    const rgdesc_system_t c_sys = sys.to_c();
    std::vector<double> out(n_dof(), 0.0);
    detail::check(
        rgdesc_pullback_metric_riemannian_hvp(
            handle_.get(),
            plan.raw(),
            &c_sys,
            euc_grad.empty() ? nullptr : euc_grad.data(),
            euc_hvp.empty() ? nullptr : euc_hvp.data(),
            v.empty() ? nullptr : v.data(),
            v.size(),
            out.empty() ? nullptr : out.data()),
        "rgdesc_pullback_metric_riemannian_hvp");
    return out;
  }

  [[nodiscard]] NormalCurvatureResult normal_curvature(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> v) const {
    const rgdesc_system_t c_sys = sys.to_c();
    NormalCurvatureResult res;
    detail::check(
        rgdesc_pullback_metric_normal_curvature(
            handle_.get(),
            plan.raw(),
            &c_sys,
            v.empty() ? nullptr : v.data(),
            v.size(),
            &res.kappa_normal,
            &res.curvature_radius,
            &res.acceleration_ratio),
        "rgdesc_pullback_metric_normal_curvature");
    return res;
  }

  [[nodiscard]] SectionalCurvatureResult sectional_curvature(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> u,
      std::span<const double> v) const {
    if (u.size() != v.size()) {
      throw Error(
          RGDESC_ERR_DIM_MISMATCH,
          "sectional_curvature: u and v lengths differ");
    }
    const rgdesc_system_t c_sys = sys.to_c();
    SectionalCurvatureResult res;
    detail::check(
        rgdesc_pullback_metric_sectional_curvature(
            handle_.get(),
            plan.raw(),
            &c_sys,
            u.empty() ? nullptr : u.data(),
            v.empty() ? nullptr : v.data(),
            u.size(),
            &res.sectional_curvature,
            &res.riemann_uvvu,
            &res.area_sq),
        "rgdesc_pullback_metric_sectional_curvature");
    return res;
  }

  [[nodiscard]] CurvatureAdaptiveRetractionResult curvature_adaptive_retract(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> v) const {
    const rgdesc_system_t c_sys = sys.to_c();
    CurvatureAdaptiveRetractionResult res;
    res.step.assign(n_dof(), 0.0);
    uint8_t clipped_u8 = 0u;
    detail::check(
        rgdesc_pullback_metric_curvature_adaptive_retract(
            handle_.get(),
            plan.raw(),
            &c_sys,
            v.empty() ? nullptr : v.data(),
            v.size(),
            res.step.empty() ? nullptr : res.step.data(),
            &res.step_scale,
            &clipped_u8,
            &res.kappa_normal,
            &res.curvature_radius),
        "rgdesc_pullback_metric_curvature_adaptive_retract");
    res.clipped = (clipped_u8 != 0u);
    return res;
  }

  [[nodiscard]] RicciCurvatureResult ricci_curvature(
      const Plan &plan,
      const SystemView &sys,
      std::span<const double> u) const {
    const rgdesc_system_t c_sys = sys.to_c();
    RicciCurvatureResult res;
    detail::check(
        rgdesc_pullback_metric_ricci_curvature(
            handle_.get(),
            plan.raw(),
            &c_sys,
            u.empty() ? nullptr : u.data(),
            u.size(),
            &res.ricci_uu,
            &res.normalized_ricci,
            &res.mean_curvature_norm),
        "rgdesc_pullback_metric_ricci_curvature");
    return res;
  }

  [[nodiscard]] ScalarCurvatureResult scalar_curvature(
      const Plan &plan,
      const SystemView &sys) const {
    const rgdesc_system_t c_sys = sys.to_c();
    ScalarCurvatureResult res;
    detail::check(
        rgdesc_pullback_metric_scalar_curvature(
            handle_.get(),
            plan.raw(),
            &c_sys,
            &res.scalar_curvature,
            &res.mean_curvature_norm,
            &res.frobenius_ii_sq,
            &res.mean_sectional_curvature),
        "rgdesc_pullback_metric_scalar_curvature");
    return res;
  }

 private:
  std::unique_ptr<rgdesc_pullback_metric_t, detail::PullbackMetricDeleter> handle_;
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

/** Classify every atom by the bonds around it, where two atoms closer than `cutoff` are bonded. */
[[nodiscard]] inline CommonNeighbors common_neighbor_analysis(
    const SystemView &sys,
    double cutoff) {
  const rgdesc_system_t c_sys = sys.to_c();
  rgdesc_cna_t *raw = nullptr;
  detail::check(rgdesc_structure_cna(&c_sys, cutoff, &raw), "rgdesc_structure_cna");
  return CommonNeighbors(raw);
}

/**
 * Classify every atom by the bonds around it, with a cutoff from the distances of its 12 or 14
 * nearest neighbours.
 */
[[nodiscard]] inline CommonNeighbors adaptive_common_neighbor_analysis(const SystemView &sys) {
  const rgdesc_system_t c_sys = sys.to_c();
  rgdesc_cna_t *raw = nullptr;
  detail::check(rgdesc_structure_adaptive_cna(&c_sys, &raw), "rgdesc_structure_adaptive_cna");
  return CommonNeighbors(raw);
}

/**
 * Compare the neighbours of every atom with ideal structures.
 *
 * An atom whose deviation is above `rmsd_max` has the class `RGDESC_STRUCTURE_OTHER` and the
 * other numbers of the closest template. Without a template the deviation is infinite.
 */
[[nodiscard]] inline TemplateMatches polyhedral_template_matching(
    const SystemView &sys,
    double rmsd_max) {
  const rgdesc_system_t c_sys = sys.to_c();
  TemplateMatches res;
  res.classes.resize(c_sys.n_atoms);
  res.rmsd.resize(c_sys.n_atoms);
  res.quaternions.resize(c_sys.n_atoms);
  res.nearest_distances.resize(c_sys.n_atoms);
  detail::check(
      rgdesc_structure_ptm(
          &c_sys,
          rmsd_max,
          res.classes.data(),
          res.rmsd.data(),
          res.quaternions.empty() ? nullptr : res.quaternions.front().data(),
          res.nearest_distances.data()),
      "rgdesc_structure_ptm");
  return res;
}

/**
 * Count the rings of three, four and five bonded atoms in which no other two atoms are bonded.
 * Two atoms closer than `cutoff` are bonded. A periodic system throws.
 */
[[nodiscard]] inline RingCensus ring_census(const SystemView &sys, double cutoff) {
  const rgdesc_system_t c_sys = sys.to_c();
  RingCensus res;
  res.atoms.resize(c_sys.n_atoms);
  detail::check(
      rgdesc_structure_rings(
          &c_sys,
          cutoff,
          res.counts.data(),
          res.atoms.empty() ? nullptr : res.atoms.front().data()),
      "rgdesc_structure_rings");
  return res;
}

#ifdef EIGEN_WORLD_VERSION
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/** Zero-copy `Eigen::Map` view over a descriptor vector, valid as long as `v`. */
[[nodiscard]] inline Eigen::Map<const Eigen::VectorXd> as_eigen_vector(
    const std::vector<double> &v) noexcept {
  return Eigen::Map<const Eigen::VectorXd>(
      v.data(), static_cast<Eigen::Index>(v.size()));
}

/** Zero-copy row-major `Eigen::Map` view over an `EvalResult` Jacobian `[dim, n_dof]`, valid as long as `res`. */
[[nodiscard]] inline Eigen::Map<const RowMajorMatrixXd> as_eigen_jacobian(
    const EvalResult &res) noexcept {
  return Eigen::Map<const RowMajorMatrixXd>(
      res.jacobian.data(),
      static_cast<Eigen::Index>(res.dim),
      static_cast<Eigen::Index>(res.n_dof));
}

/** Zero-copy `Eigen::Map` view over a `PullbackResult` Cartesian step, valid as long as `res`. */
[[nodiscard]] inline Eigen::Map<const Eigen::VectorXd> as_eigen_step(
    const PullbackResult &res) noexcept {
  return Eigen::Map<const Eigen::VectorXd>(
      res.step.data(), static_cast<Eigen::Index>(res.step.size()));
}

/** A matrix of doubles that keeps every row together in memory. */
template <typename Derived>
concept EigenRowsInMemory =
    std::is_same_v<typename Derived::Scalar, double> && static_cast<bool>(Derived::IsRowMajor) &&
    (static_cast<unsigned int>(Derived::Flags) & Eigen::DirectAccessBit) != 0u;

/**
 * View the rows of an `N x 3` row-major matrix as atoms in free space.
 *
 * Nothing is copied, so the matrix has to outlive the view. The transpose of a `3 x N`
 * column-major matrix has the same order in memory and is accepted. A column-major `N x 3`
 * matrix and an expression such as `2.0 * positions` have no rows to point to and do not
 * compile: assign them to a `RowMajorMatrixXd` and view that one. Rows with a gap between
 * them, such as three columns of a wider matrix, throw `RGDESC_ERR_INVALID_GEOMETRY`.
 */
template <EigenRowsInMemory Derived>
[[nodiscard]] SystemView system_from_eigen(
    const Eigen::MatrixBase<Derived> &positions_nx3,
    std::span<const uint32_t> atomic_numbers = {},
    std::span<const uint8_t> moving_mask = {}) {
  const Derived &rows = positions_nx3.derived();
  if (rows.cols() != 3) {
    throw Error(
        RGDESC_ERR_INVALID_GEOMETRY,
        "system_from_eigen: expected an N x 3 row-major matrix");
  }
  if (rows.innerStride() != 1 || (rows.rows() > 1 && rows.outerStride() != 3)) {
    throw Error(
        RGDESC_ERR_INVALID_GEOMETRY,
        "system_from_eigen: the rows have gaps between them; copy them to a RowMajorMatrixXd");
  }
  return SystemView::free(
      std::span<const double>(rows.data(), static_cast<size_t>(rows.size())),
      atomic_numbers,
      moving_mask);
}
#endif  // EIGEN_WORLD_VERSION


/**
 * Fit of `mobile` onto `reference`. A null `config` is the default.
 * An improper translation returns `RGDESC_ERR_INVALID_CONFIG` from the library.
 * The message names `Motion::Rigid` or `Periodic::Rotate`, for the option in use.
 */
[[nodiscard]] inline rgdesc_align_fit_t align_fit(
    const rgdesc_align_cloud_t &reference,
    const rgdesc_align_cloud_t &mobile,
    const rgdesc_align_fit_config_t *config = nullptr) {
  rgdesc_align_fit_t out{};
  detail::check(rgdesc_align_fit(&reference, &mobile, config, &out), "rgdesc_align_fit");
  return out;
}

/** Places of the mobile points. `mobile` and the result hold `3 * n_atoms` doubles. */
[[nodiscard]] inline std::vector<double> align_apply(
    const rgdesc_align_fit_t &fit,
    std::span<const double> mobile) {
  if (mobile.size() % 3 != 0) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "rgdesc_align_apply: the coordinates are not groups of three");
  }
  std::vector<double> placed(mobile.size());
  detail::check(
      rgdesc_align_apply(&fit, mobile.empty() ? nullptr : mobile.data(), mobile.size() / 3,
                         placed.empty() ? nullptr : placed.data()),
      "rgdesc_align_apply");
  return placed;
}

/** RMSD. `mode` 0 fits the clouds first and `mode` 1 uses the coordinates as given. */
[[nodiscard]] inline double align_rmsd(
    const rgdesc_align_cloud_t &reference,
    const rgdesc_align_cloud_t &mobile,
    uint32_t mode,
    const rgdesc_align_fit_config_t *config = nullptr) {
  double rmsd = 0.0;
  detail::check(rgdesc_align_rmsd(&reference, &mobile, config, mode, &rmsd), "rgdesc_align_rmsd");
  return rmsd;
}

/** One fit for each frame of `reference.n_atoms` points. */
[[nodiscard]] inline std::vector<rgdesc_align_fit_t> align_fit_batch(
    const rgdesc_align_cloud_t &reference,
    std::span<const double> frames,
    const rgdesc_align_fit_config_t *config = nullptr) {
  const size_t stride = reference.n_atoms * 3;
  if (stride == 0 || frames.size() % stride != 0) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "rgdesc_align_fit_batch: the frames do not match the reference");
  }
  const size_t n_frames = frames.size() / stride;
  std::vector<rgdesc_align_fit_t> out(n_frames);
  detail::check(
      rgdesc_align_fit_batch(&reference, frames.data(), n_frames, config, out.data()),
      "rgdesc_align_fit_batch");
  return out;
}

/** Row-major RMSD matrix. `mode` is the same as for `align_rmsd`. */
[[nodiscard]] inline std::vector<double> align_rmsd_matrix(
    std::span<const double> frames,
    size_t n_atoms,
    uint32_t mode,
    const rgdesc_align_fit_config_t *config = nullptr) {
  const size_t stride = n_atoms * 3;
  if (stride == 0 || frames.size() % stride != 0) {
    throw Error(RGDESC_ERR_DIM_MISMATCH, "rgdesc_align_rmsd_matrix: the frames are incomplete");
  }
  const size_t n_frames = frames.size() / stride;
  std::vector<double> out(n_frames * n_frames);
  detail::check(
      rgdesc_align_rmsd_matrix(frames.data(), n_frames, n_atoms, config, mode, out.data()),
      "rgdesc_align_rmsd_matrix");
  return out;
}

/** Pairs within each species. The three buffers have `capacity` entries. */
inline void align_assign(
    const rgdesc_align_cloud_t &reference,
    const rgdesc_align_cloud_t &mobile,
    rgdesc_align_assign_out_t &out,
    const rgdesc_align_assign_config_t *config = nullptr) {
  detail::check(rgdesc_align_assign(&reference, &mobile, config, &out), "rgdesc_align_assign");
}

/** Whether the clouds hold the same atoms within `tolerance`. `rule` 0 is optimal. */
[[nodiscard]] inline bool align_identical(
    const rgdesc_align_cloud_t &reference,
    const rgdesc_align_cloud_t &mobile,
    double tolerance,
    uint32_t rule = 0) {
  uint8_t same = 0;
  detail::check(
      rgdesc_align_identical(&reference, &mobile, tolerance, rule, &same),
      "rgdesc_align_identical");
  return same != 0;
}

/** Match of `mobile` onto `reference`. A null `config` is `rgdesc_align_match_config_default`. */
inline void align_match(
    const rgdesc_align_cloud_t &reference,
    const rgdesc_align_cloud_t &mobile,
    rgdesc_align_match_out_t &out,
    const rgdesc_align_match_config_t *config = nullptr) {
  detail::check(rgdesc_align_match(&reference, &mobile, config, &out), "rgdesc_align_match");
}

}  // namespace rgdesc

#endif /* RGDESC_HPP */
