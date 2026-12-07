// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "patch_advection_layout.hpp"
#include "../../include/tensorfem/sparse_tt.hpp"

#include <algorithm>
#include <chrono>
#include <vector>

namespace patch_advection
{

/** Store only coupled patch blocks as tensor-train matrices. */
struct BlockOperator
{
  BlockTrainMatrix blocks;
  boba::Matrix<boba::host_space, size_t> mask;
  size_t nonzero_blocks = 0;

  BlockTrain operator*(const BlockTrain& state) const
  {
    return boba::apply_masked(blocks, state, mask);
  }
};

/** Timings and occupied sizes for sparse block assembly and TT compression. */
struct OperatorSetupStats
{
  double assembly_seconds = 0.0;
  double compression_seconds = 0.0;
  size_t sparse_entries = 0;
  size_t reduced_unfolding_entries = 0;
  size_t max_active_rows = 0;
  size_t max_active_cols = 0;
  size_t max_rank = 0;
};

/**
 * @brief Assemble the mass-inverted DG update directly into sparse TT blocks.
 *
 * An element's mass inverse mixes only its own rows. Apply it to the union of
 * sparse advection columns coupled to that element, then collect the resulting
 * entries by patch. Compression factors only occupied unfolding rows and
 * columns. Neither stage constructs a dense patch-by-patch matrix.
 */
inline BlockOperator assemble_patch_operator(
  const mfem::FiniteElementSpace& fes, const mfem::SparseMatrix& mass,
  const mfem::SparseMatrix& advection, const PatchLayout& layout,
  OperatorSetupStats& stats)
{
  stats = {};
  const auto assembly_start = std::chrono::steady_clock::now();
  const boba::Multiindexer<2> block_ids({layout.patches, layout.patches});
  std::vector<std::vector<tensor_fem::SparseMatrixEntry>> entries(block_ids.size());
  const int* offsets = advection.GetI();
  const int* columns = advection.GetJ();
  const double* values = advection.GetData();
  std::vector<int> column_positions(static_cast<size_t>(fes.GetVSize()));
  std::vector<int> coupled_columns;
  mfem::Array<int> dofs;
  for (int element = 0; element < fes.GetNE(); ++element)
  {
    fes.GetElementDofs(element, dofs);
    coupled_columns.clear();
    for (int i = 0; i < dofs.Size(); ++i)
    {
      for (int k = offsets[dofs[i]]; k < offsets[dofs[i] + 1]; ++k)
      {
        coupled_columns.push_back(columns[k]);
      }
    }
    std::sort(coupled_columns.begin(), coupled_columns.end());
    coupled_columns.erase(
      std::unique(coupled_columns.begin(), coupled_columns.end()),
      coupled_columns.end());
    if (coupled_columns.empty()) { continue; }
    for (size_t j = 0; j < coupled_columns.size(); ++j)
    {
      column_positions[static_cast<size_t>(coupled_columns[j])] = static_cast<int>(j);
    }
    mfem::DenseMatrix local_mass(dofs.Size());
    mfem::DenseMatrix local_operator(dofs.Size(),
                                     static_cast<int>(coupled_columns.size()));
    local_operator = 0.0;
    for (int i = 0; i < dofs.Size(); ++i)
    {
      for (int j = 0; j < dofs.Size(); ++j)
      {
        local_mass(i, j) = mass(dofs[i], dofs[j]);
      }
      for (int k = offsets[dofs[i]]; k < offsets[dofs[i] + 1]; ++k)
      {
        local_operator(i, column_positions[static_cast<size_t>(columns[k])]) += values[k];
      }
    }
    mfem::DenseMatrixInverse inverse_mass(local_mass, true);
    inverse_mass.Mult(local_operator);
    for (size_t j = 0; j < coupled_columns.size(); ++j)
    {
      const size_t global_col = static_cast<size_t>(coupled_columns[j]);
      const size_t col_patch = layout.patch_of_dof[global_col];
      const size_t col = layout.local_of_dof[global_col];
      for (int i = 0; i < dofs.Size(); ++i)
      {
        const double value = local_operator(i, static_cast<int>(j));
        if (std::abs(value) <= 0.0) { continue; }
        const size_t global_row = static_cast<size_t>(dofs[i]);
        const size_t row_patch = layout.patch_of_dof[global_row];
        const size_t row = layout.local_of_dof[global_row];
        entries[block_ids.index({row_patch, col_patch})].push_back({row, col, value});
      }
    }
  }
  stats.assembly_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - assembly_start).count();

  const auto compression_start = std::chrono::steady_clock::now();
  BlockOperator result{BlockTrainMatrix(layout.patches, layout.patches),
                       boba::Matrix<boba::host_space, size_t>(
                         {layout.patches, layout.patches}), 0};
  auto mask = result.mask.view();
  for (size_t row = 0; row < layout.patches; ++row)
  {
    for (size_t col = 0; col < layout.patches; ++col)
    {
      const auto& block_entries = entries[block_ids.index({row, col})];
      double norm_squared = 0.0;
      for (const auto& entry : block_entries) { norm_squared += entry.value * entry.value; }
      if (std::sqrt(norm_squared) <= 1.0e-13)
      {
        mask({row, col}) = 0;
        continue;
      }
      tensor_fem::SparseTTCompressionStats block_stats;
      result.blocks({row, col}) = tensor_fem::compress_sparse_matrix_to_tt_2d(
        block_entries, {layout.mode_size, layout.mode_size},
        {layout.mode_size, layout.mode_size}, 1.0e-12, 0.0, &block_stats);
      stats.sparse_entries += block_stats.entries;
      stats.reduced_unfolding_entries += block_stats.active_rows * block_stats.active_cols;
      stats.max_active_rows = std::max(stats.max_active_rows, block_stats.active_rows);
      stats.max_active_cols = std::max(stats.max_active_cols, block_stats.active_cols);
      stats.max_rank = std::max(stats.max_rank, block_stats.rank);
      mask({row, col}) = 1;
      ++result.nonzero_blocks;
    }
  }
  stats.compression_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - compression_start).count();
  return result;
}

/** Build I - alpha A blockwise, retaining only coupled patch blocks. */
inline BlockOperator make_stage_operator(const BlockOperator& spatial,
                                          const PatchLayout& layout,
                                          double alpha)
{
  BlockOperator result{BlockTrainMatrix(layout.patches, layout.patches),
                       spatial.mask, spatial.nonzero_blocks};
  auto mask = result.mask.view();
  for (size_t row = 0; row < layout.patches; ++row)
  {
    for (size_t col = 0; col < layout.patches; ++col)
    {
      if (mask({row, col}) != 0)
      {
        result.blocks({row, col}) = spatial.blocks({row, col});
        result.blocks({row, col}) *= -alpha;
      }
      if (row == col)
      {
        TrainMatrix identity({layout.mode_size, layout.mode_size},
                             {layout.mode_size, layout.mode_size});
        identity.set_to_identity_train();
        identity.svd_tolerance_absolute = 0.0;
        if (mask({row, col}) != 0)
        {
          result.blocks({row, col}) += identity;
          result.blocks({row, col}).svd_tolerance_absolute = 0.0;
          result.blocks({row, col}).round();
        }
        else
        {
          result.blocks({row, col}) = identity;
          mask({row, col}) = 1;
          ++result.nonzero_blocks;
        }
      }
    }
  }
  return result;
}

/** Apply the assembled MFEM operator and DG inverse mass to a full vector. */
struct FullOperator
{
  const mfem::FiniteElementSpace& fes;
  const mfem::SparseMatrix& mass;
  const mfem::SparseMatrix& advection;

  Vector operator*(const Vector& state) const
  {
    mfem::Vector input(fes.GetVSize()), output(fes.GetVSize());
    auto view = state.const_view();
    for (int i = 0; i < fes.GetVSize(); ++i)
    {
      input(i) = view(static_cast<size_t>(i));
    }
    advection.Mult(input, output);
    tensor_fem::apply_inverse_dg_mass_to_vector(fes, mass, output);
    return tensor_fem::vector_to_boba_vector(output);
  }
};

} // namespace patch_advection
