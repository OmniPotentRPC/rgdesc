// Views between Eigen matrices and rgdesc.
#include <Eigen/Core>

#include "rgdesc.hpp"

#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

namespace {

using Rows = rgdesc::RowMajorMatrixXd;
using Columns = Eigen::Matrix3Xd;

template <typename Matrix>
concept Viewable =
    requires(const Matrix &positions) { rgdesc::system_from_eigen(positions); };

static_assert(Viewable<Rows>);
static_assert(Viewable<Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>);
static_assert(Viewable<Eigen::Map<const Rows>>);
static_assert(Viewable<Eigen::Transpose<const Columns>>);
// No rows in memory: a view would point into a copy that no longer exists.
static_assert(!Viewable<Eigen::MatrixXd>);
static_assert(!Viewable<decltype(2.0 * std::declval<const Rows &>())>);
static_assert(!Viewable<Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>>);

template <typename Matrix>
bool refused(const Matrix &positions) {
  try {
    static_cast<void>(rgdesc::system_from_eigen(positions));
  } catch (const rgdesc::Error &error) {
    return error.status() == RGDESC_ERR_INVALID_GEOMETRY;
  }
  return false;
}

}  // namespace

int main() {
  const std::vector<double> positions = {
      0.0, 0.0, 0.0, 1.1, 0.1, -0.2, -0.4, 1.0, 0.3, 0.2, -0.9, 1.2, -1.3, -0.5, 0.6,
  };
  const std::vector<uint32_t> species = {6, 1, 7, 8, 1};
  const auto plan = rgdesc::Plan::soap(rgdesc_soap_config_default());
  const auto atoms = rgdesc::SystemView::free(positions, species);
  const auto features = plan.eval(atoms);
  const auto expected = plan.eval_with_jacobian(atoms);

  // One atom per row.
  const Rows rows = Eigen::Map<const Rows>(positions.data(), 5, 3);
  const auto view = rgdesc::system_from_eigen(rows, species);
  assert(view.positions.data() == rows.data());
  assert(view.n_atoms() == 5u);
  const auto result = plan.eval_with_jacobian(view);
  assert(result.values == expected.values);
  assert(result.jacobian == expected.jacobian);

  // One atom per column is the same order in memory.
  const Columns columns = rows.transpose();
  const auto transposed = rgdesc::system_from_eigen(columns.transpose(), species);
  assert(transposed.positions.data() == columns.data());
  assert(plan.eval(transposed) == features);

  // Rows of a larger matrix follow each other, three columns of a wider one do not.
  Rows tall = Rows::Constant(8, 3, 99.0);
  tall.middleRows(2, 5) = rows;
  assert(plan.eval(rgdesc::system_from_eigen(tall.middleRows(2, 5), species)) == features);
  Rows wide = Rows::Constant(5, 4, 99.0);
  wide.leftCols(3) = rows;
  assert(refused(wide.leftCols(3)));
  assert(refused(wide));
  assert(!refused(wide.block(0, 0, 1, 3)));

  // Results of the library as Eigen matrices.
  const auto values = rgdesc::as_eigen_vector(expected.values);
  assert(values.data() == expected.values.data());
  assert(static_cast<size_t>(values.size()) == expected.dim);
  const auto jacobian = rgdesc::as_eigen_jacobian(expected);
  assert(static_cast<size_t>(jacobian.rows()) == expected.dim && jacobian.cols() == 15);
  for (Eigen::Index row = 0; row < jacobian.rows(); ++row) {
    for (Eigen::Index col = 0; col < jacobian.cols(); ++col) {
      assert(jacobian(row, col) ==
             expected.jac(static_cast<size_t>(row), static_cast<size_t>(col)));
    }
  }
  const std::vector<double> desired(expected.dim, 1e-3);
  const auto pulled =
      rgdesc::pullback(expected.jacobian, expected.dim, expected.n_dof, desired);
  const auto step = rgdesc::as_eigen_step(pulled);
  assert(step.size() == 15 && step.data() == pulled.step.data());
  assert(step.norm() > 0.0);

  std::cout << "eigen_test: ALL PASSED (Eigen " << EIGEN_WORLD_VERSION << '.'
            << EIGEN_MAJOR_VERSION << '.' << EIGEN_MINOR_VERSION << ")\n";
  return 0;
}
