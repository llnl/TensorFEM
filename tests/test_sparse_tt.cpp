// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../include/tensorfem/sparse_tt.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace
{
using Matrix = boba::Matrix<boba::host_space, double>;
using Entry = tensor_fem::SparseMatrixEntry;

/** Check matrix reconstruction independently of the compressor's unfolding. */
void check_reconstruction(const std::vector<Entry>& entries,
                          boba::Array<size_t, 2> row_modes,
                          boba::Array<size_t, 2> col_modes,
                          const Matrix& expected, size_t expected_rank = 0,
                          double relative_tolerance = 1.0e-12,
                          double absolute_tolerance = 0.0,
                          boba::Array<size_t, 2> expected_active_modes = {0, 0})
{
  tensor_fem::SparseTTCompressionStats stats;
  const auto tt = tensor_fem::compress_sparse_matrix_to_tt_2d(
    entries, row_modes, col_modes, relative_tolerance, absolute_tolerance, &stats);
  const double error = boba::norm_difference_frobenius(tt.decompress(), expected);
  boba_always_assert(error <= 1.0e-11 * (1.0 + boba::norm_frobenius(expected)),
                     "Sparse TT matrix reconstruction failed.");
  if (expected_rank > 0)
  {
    boba_always_assert_equal(stats.rank, expected_rank,
                             "Unexpected sparse TT matrix rank.");
  }
  if (expected_active_modes[0] > 0)
  {
    boba_always_assert_equal(stats.active_rows, expected_active_modes[0],
                             "Unexpected active unfolding row count.");
    boba_always_assert_equal(stats.active_cols, expected_active_modes[1],
                             "Unexpected active unfolding column count.");
  }
}

/** A rectangular Kronecker product with scattered support and duplicate entries. */
void check_rectangular_product()
{
  const boba::Multiindexer<2> rows({3, 2}), cols({2, 4});
  Matrix left({3, 2}), right({2, 4});
  left.fill_with_zeros();
  right.fill_with_zeros();
  auto left_view = left.view();
  auto right_view = right.view();
  left_view({0, 0}) = 1.0;
  left_view({2, 0}) = -2.0;
  left_view({1, 1}) = 3.0;
  right_view({0, 0}) = 2.0;
  right_view({1, 2}) = -1.0;
  right_view({0, 3}) = 0.5;
  Matrix expected({rows.size(), cols.size()});
  auto expected_view = expected.view();
  std::vector<Entry> entries;
  for (size_t col = 0; col < cols.size(); ++col)
  {
    const auto [cx, cy] = cols.multiindex(col);
    for (size_t row = 0; row < rows.size(); ++row)
    {
      const auto [rx, ry] = rows.multiindex(row);
      const double value = left_view({rx, cx}) * right_view({ry, cy});
      expected_view({row, col}) = value;
      if (std::abs(value) > 0.0)
      {
        entries.push_back({row, col, 0.25 * value});
        entries.push_back({row, col, 0.75 * value});
      }
    }
  }
  entries.push_back({0, 1, 0.0});
  check_reconstruction(entries, rows.sizes(), cols.sizes(), expected, 1,
                       1.0e-12, 0.0, {3, 3});
}

/** Two orthogonal unfolding entries exercise relative and absolute truncation. */
void check_truncation()
{
  const boba::Multiindexer<2> rows({2, 3}), cols({3, 2});
  const std::vector<Entry> entries{
    {rows.index({0, 0}), cols.index({0, 0}), 4.0},
    {rows.index({1, 2}), cols.index({2, 1}), 1.0e-6}};
  Matrix expected({rows.size(), cols.size()});
  expected.fill_with_zeros();
  auto view = expected.view();
  for (const auto& entry : entries) { view({entry.row, entry.col}) = entry.value; }
  check_reconstruction(entries, rows.sizes(), cols.sizes(), expected, 2);
  view({entries[1].row, entries[1].col}) = 0.0;
  check_reconstruction(entries, rows.sizes(), cols.sizes(), expected, 1, 1.0e-3);
  check_reconstruction(entries, rows.sizes(), cols.sizes(), expected, 1, 0.0, 2.0e-6);
}

/** Empty and cancelling entries must represent a zero matrix without an empty rank. */
void check_zero_matrices()
{
  Matrix expected({6, 8});
  expected.fill_with_zeros();
  check_reconstruction({}, {3, 2}, {2, 4}, expected, 1);
  check_reconstruction({{5, 7, 1.0}, {5, 7, -1.0}}, {3, 2}, {2, 4}, expected, 1);
}

/** A fully populated rectangular matrix also works when no support can be removed. */
void check_full_support()
{
  Matrix expected({6, 8});
  auto view = expected.view();
  std::vector<Entry> entries;
  for (size_t col = 0; col < 8; ++col)
  {
    for (size_t row = 0; row < 6; ++row)
    {
      const double value = std::sin(0.7 * static_cast<double>(row) +
                                     0.3 * static_cast<double>(col)) +
                           0.1 * static_cast<double>(row * col);
      view({row, col}) = value;
      entries.push_back({row, col, value});
    }
  }
  check_reconstruction(entries, {3, 2}, {2, 4}, expected);
}
} // namespace

int main()
{
  boba::init();
  check_rectangular_product();
  check_truncation();
  check_zero_matrices();
  check_full_support();
  std::cout << "Sparse TT compression checks passed.\n";
  boba::finalize();
}
