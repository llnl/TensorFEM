// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "tensor_fem.hpp"

#include <cstdint>

namespace tensor_fem
{

/** Copy a finalized MFEM sparse matrix to sorted host CSR in MFEM DOF order. */
inline boba::CSRMatrix<boba::host_space, double> sparse_matrix_to_boba_csr(
  const mfem::SparseMatrix& matrix)
{
  boba_always_assert(matrix.Finalized(), "MFEM sparse matrix must be finalized.");
  mfem::SparseMatrix sorted(matrix);
  sorted.SortColumnIndices();
  const size_t rows = static_cast<size_t>(sorted.Height());
  const size_t cols = static_cast<size_t>(sorted.Width());
  const int* offsets = sorted.GetI();
  const int* columns = sorted.GetJ();
  const double* values = sorted.GetData();
  const size_t entries = static_cast<size_t>(offsets[rows]);
  boba::CSRMatrix<boba::host_space, double> result(rows, cols);
  result.m_column_indices.resize({entries});
  result.m_values.resize({entries});
  auto output_offsets = result.m_row_offsets.view();
  auto output_columns = result.m_column_indices.view();
  auto output_values = result.m_values.view();
  for (size_t row = 0; row <= rows; ++row)
  {
    output_offsets(row) = static_cast<std::int64_t>(offsets[row]);
  }
  for (size_t entry = 0; entry < entries; ++entry)
  {
    output_columns(entry) = static_cast<std::int64_t>(columns[entry]);
    output_values(entry) = values[entry];
  }
  return result;
}

} // namespace tensor_fem
