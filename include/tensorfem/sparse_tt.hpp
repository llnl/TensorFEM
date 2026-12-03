// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "boba.hpp"

#include <cmath>
#include <limits>
#include <span>
#include <vector>

namespace tensor_fem
{

/** A matrix entry with flattened row and column indices in tensor ordering. */
struct SparseMatrixEntry
{
  size_t row;
  size_t col;
  double value;
};

/** Dimensions of the populated two-mode unfolding and its retained TT rank. */
struct SparseTTCompressionStats
{
  size_t entries = 0;
  size_t active_rows = 0;
  size_t active_cols = 0;
  size_t rank = 1;
};

/**
 * @brief Compress sparse matrix entries into a two-mode tensor-train matrix.
 *
 * Row and column modes use Multiindexer's first-coordinate-fastest ordering.
 * The TT unfolding groups (row_0, col_0) and (row_1, col_1). Only populated
 * unfolding rows and columns enter the SVD; zero positions are restored in
 * the cores afterward. This preserves the matrix and its singular values
 * before the requested truncation, without a dense full-size unfolding.
 * Duplicate matrix coordinates are summed. An empty matrix returns a zero TT.
 */
inline boba::TensorTrainMatrix<2, boba::host_space, double>
compress_sparse_matrix_to_tt_2d(
  std::span<const SparseMatrixEntry> entries,
  boba::Array<size_t, 2> row_modes, boba::Array<size_t, 2> col_modes,
  double relative_tolerance = 1.0e-12, double absolute_tolerance = 0.0,
  SparseTTCompressionStats* diagnostics = nullptr)
{
  boba_always_assert(row_modes[0] > 0 && row_modes[1] > 0 &&
                     col_modes[0] > 0 && col_modes[1] > 0,
                     "Sparse TT matrix modes must be positive.");
  boba_always_assert(std::isfinite(relative_tolerance) &&
                     relative_tolerance >= 0.0 &&
                     std::isfinite(absolute_tolerance) &&
                     absolute_tolerance >= 0.0,
                     "Sparse TT compression tolerances must be nonnegative.");
  const boba::Multiindexer<2> matrix_rows(row_modes), matrix_cols(col_modes);
  const boba::Multiindexer<2> left_modes({row_modes[0], col_modes[0]});
  const boba::Multiindexer<2> right_modes({row_modes[1], col_modes[1]});
  constexpr size_t unused = std::numeric_limits<size_t>::max();
  std::vector<size_t> left_map(left_modes.size(), unused);
  std::vector<size_t> right_map(right_modes.size(), unused);
  std::vector<SparseMatrixEntry> unfolded;
  unfolded.reserve(entries.size());
  for (const auto& entry : entries)
  {
    boba_always_assert(entry.row < matrix_rows.size() &&
                       entry.col < matrix_cols.size() &&
                       std::isfinite(entry.value),
                       "Sparse TT matrix entry is invalid.");
    if (std::abs(entry.value) <= 0.0) { continue; }
    const auto [rx, ry] = matrix_rows.multiindex(entry.row);
    const auto [cx, cy] = matrix_cols.multiindex(entry.col);
    const size_t left = left_modes.index({rx, cx});
    const size_t right = right_modes.index({ry, cy});
    left_map[left] = 0;
    right_map[right] = 0;
    unfolded.push_back({left, right, entry.value});
  }
  std::vector<size_t> active_left, active_right;
  for (size_t i = 0; i < left_map.size(); ++i)
  {
    if (left_map[i] == unused) { continue; }
    left_map[i] = active_left.size();
    active_left.push_back(i);
  }
  for (size_t i = 0; i < right_map.size(); ++i)
  {
    if (right_map[i] == unused) { continue; }
    right_map[i] = active_right.size();
    active_right.push_back(i);
  }
  boba::TensorTrainMatrix<2, boba::host_space, double> result(row_modes, col_modes);
  result.svd_tolerance_relative = relative_tolerance;
  result.svd_tolerance_absolute = absolute_tolerance;
  if (diagnostics != nullptr)
  {
    *diagnostics = {unfolded.size(), active_left.size(), active_right.size(), 1};
  }
  if (unfolded.empty()) { return result; }

  boba::Matrix<boba::host_space, double> reduced(
    {active_left.size(), active_right.size()});
  reduced.fill_with_zeros();
  auto reduced_view = reduced.view();
  for (const auto& entry : unfolded)
  {
    reduced_view({left_map[entry.row], right_map[entry.col]}) += entry.value;
  }
  boba::SVD<boba::host_space, double> svd;
  svd.tolerance_relative = relative_tolerance;
  svd.tolerance_absolute = absolute_tolerance;
  svd(reduced);
  const size_t rank = svd.significant_singular_values;
  result.cores[0].resize({1, row_modes[0], col_modes[0], rank});
  result.cores[1].resize({rank, row_modes[1], col_modes[1], 1});
  result.cores[0].fill_with_zeros();
  result.cores[1].fill_with_zeros();
  auto left_core = result.cores[0].view();
  auto right_core = result.cores[1].view();
  const auto u = svd.U.const_view();
  const auto v = svd.V.const_view();
  const auto singular_values = svd.S.const_view();
  for (size_t i = 0; i < active_left.size(); ++i)
  {
    const auto [rx, cx] = left_modes.multiindex(active_left[i]);
    for (size_t k = 0; k < rank; ++k)
    {
      left_core({0, rx, cx, k}) = u({i, k});
    }
  }
  for (size_t i = 0; i < active_right.size(); ++i)
  {
    const auto [ry, cy] = right_modes.multiindex(active_right[i]);
    for (size_t k = 0; k < rank; ++k)
    {
      right_core({k, ry, cy, 0}) = singular_values(k) * v({i, k});
    }
  }
  if (diagnostics != nullptr) { diagnostics->rank = rank; }
  return result;
}

} // namespace tensor_fem
