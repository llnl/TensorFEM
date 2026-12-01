// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "../../include/tensorfem/advection.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace star_advection
{

using Vector = boba::Vector<boba::host_space, double>;
using Matrix = boba::Matrix<boba::host_space, double>;
using Train = boba::TensorTrain<2, boba::host_space, double>;
using TrainMatrix = boba::TensorTrainMatrix<2, boba::host_space, double>;
using BlockTrain = boba::BlockVector<Train>;
using BlockTrainMatrix = boba::BlockOperator<TrainMatrix>;

/** Map the DG degrees of freedom in each NURBS patch to two tensor modes. */
struct PatchLayout
{
  size_t patches;
  size_t side;
  size_t basis;
  size_t mode_size;
  size_t patch_dofs;
  size_t elements_per_patch;
  std::vector<std::vector<int>> to_mfem;
  std::vector<size_t> patch_of_dof;
  std::vector<size_t> local_of_dof;

  PatchLayout(const mfem::Mesh& mesh, const mfem::FiniteElementSpace& fes,
              size_t order, size_t patch_count)
    : patches(patch_count),
      side(static_cast<size_t>(std::sqrt(mesh.GetNE() / patches))),
      basis(order + 1), mode_size(side * basis),
      patch_dofs(mode_size * mode_size),
      elements_per_patch(side * side),
      to_mfem(patches, std::vector<int>(patch_dofs, -1)),
      patch_of_dof(static_cast<size_t>(fes.GetVSize()), patches),
      local_of_dof(static_cast<size_t>(fes.GetVSize()), patch_dofs)
  {
    boba_always_assert(patches > 0, "The star mesh has no NURBS patches.");
    boba_always_assert_equal(elements_per_patch * patches,
                             static_cast<size_t>(mesh.GetNE()),
                             "Each patch must have the same square element grid.");
    boba_always_assert_equal(patch_dofs * patches,
                             static_cast<size_t>(fes.GetVSize()),
                             "The DG space must have disjoint patch degrees of freedom.");
    // MFEM stores elements patch-major and element DOFs with the first basis
    // coordinate fastest. Patch tensor modes pair each basis coordinate with
    // its element coordinate.
    const boba::Multiindexer<2> patch_elements({side, side});
    const boba::Multiindexer<2> mesh_elements({elements_per_patch, patches});
    const boba::Multiindexer<2> element_dofs({basis, basis});
    const boba::Multiindexer<4> tensor_dofs({basis, side, basis, side});
    for (size_t patch = 0; patch < patches; ++patch)
    {
      for (size_t local_element = 0; local_element < elements_per_patch;
           ++local_element)
      {
        const auto [ei, ej] = patch_elements.multiindex(local_element);
        const int element = static_cast<int>(
          mesh_elements.index({local_element, patch}));
        mfem::Array<int> dofs;
        fes.GetElementDofs(element, dofs);
        boba_always_assert_equal(dofs.Size(), static_cast<int>(basis * basis),
                                 "Expected a tensor-product DG element.");
        for (size_t lj = 0; lj < basis; ++lj)
        {
          for (size_t li = 0; li < basis; ++li)
          {
            const size_t local = tensor_dofs.index({li, ei, lj, ej});
            const int global = dofs[static_cast<int>(
              element_dofs.index({li, lj}))];
            boba_always_assert(global >= 0 && global < fes.GetVSize(),
                               "Unexpected signed DG degree of freedom.");
            boba_always_assert(to_mfem[patch][local] == -1,
                               "A patch degree of freedom was assigned twice.");
            to_mfem[patch][local] = global;
            patch_of_dof[static_cast<size_t>(global)] = patch;
            local_of_dof[static_cast<size_t>(global)] = local;
          }
        }
      }
    }
    boba_always_assert(std::all_of(patch_of_dof.begin(), patch_of_dof.end(),
      [this](size_t patch) { return patch < patches; }),
      "Every DG degree of freedom must belong to a patch.");
  }
};

/** Convert an MFEM-ordered vector to equal-sized tensor-product patch vectors. */
inline boba::BlockVector<Vector> split_vector(const mfem::Vector& input,
                                               const PatchLayout& layout)
{
  boba_always_assert_equal(input.Size(),
                           static_cast<int>(layout.patches * layout.patch_dofs),
                           "The vector size does not match the patch layout.");
  boba::BlockVector<Vector> result(layout.patches);
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    result(patch).resize({layout.patch_dofs});
    auto view = result(patch).view();
    for (size_t local = 0; local < layout.patch_dofs; ++local)
    {
      view(local) = input(layout.to_mfem[patch][local]);
    }
  }
  return result;
}

/** Reassemble patch vectors in the finite element space's global ordering. */
inline Vector join_vector(const boba::BlockVector<Vector>& input,
                          const PatchLayout& layout)
{
  Vector result({layout.patches * layout.patch_dofs});
  auto view = result.view();
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    auto block = input(patch).const_view();
    for (size_t local = 0; local < layout.patch_dofs; ++local)
    {
      view(static_cast<size_t>(layout.to_mfem[patch][local])) = block(local);
    }
  }
  return result;
}

/** Decompress the block tensor train and restore MFEM degree-of-freedom order. */
inline Vector join_vector(const BlockTrain& input, const PatchLayout& layout)
{
  boba::BlockVector<Vector> blocks(layout.patches);
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    blocks(patch) = boba::flatten(input(patch).decompress());
  }
  return join_vector(blocks, layout);
}

/** Compress each patch vector into a two-mode tensor train. */
inline BlockTrain compress_blocks(const boba::BlockVector<Vector>& input,
                                  const PatchLayout& layout)
{
  BlockTrain result(layout.patches);
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    result(patch) = boba::compress_to_TensorTrain<2>(
      boba::reshape<2>(input(patch), {layout.mode_size, layout.mode_size}),
      1.0e-12, 0.0);
  }
  return result;
}

/** Assemble M^{-1}K as a dense matrix for each pair of NURBS patches. */
inline boba::BlockOperator<Matrix> assemble_patch_matrices(
  const mfem::FiniteElementSpace& fes, const mfem::SparseMatrix& mass,
  const mfem::SparseMatrix& advection, const PatchLayout& layout)
{
  boba::BlockOperator<Matrix> result(layout.patches, layout.patches);
  const boba::Multiindexer<2> block_ids({layout.patches, layout.patches});
  // Each populated block is resized once, so its cached view remains valid
  // through sparse assembly and the element mass inverses below.
  std::vector<std::optional<Matrix::view_type>> block_views(block_ids.size());
  const int* offsets = advection.GetI();
  const int* columns = advection.GetJ();
  const double* entries = advection.GetData();
  for (int global_row = 0; global_row < fes.GetVSize(); ++global_row)
  {
    const size_t row = layout.patch_of_dof[static_cast<size_t>(global_row)];
    const size_t local_row = layout.local_of_dof[static_cast<size_t>(global_row)];
    for (int k = offsets[global_row]; k < offsets[global_row + 1]; ++k)
    {
      const size_t global_col = static_cast<size_t>(columns[k]);
      const size_t col = layout.patch_of_dof[global_col];
      const size_t local_col = layout.local_of_dof[global_col];
      auto& block_view = block_views[block_ids.index({row, col})];
      if (!block_view)
      {
        auto& block = result({row, col});
        block.resize({layout.patch_dofs, layout.patch_dofs});
        block.fill_with_zeros();
        block_view.emplace(block.view());
      }
      (*block_view)({local_row, local_col}) += entries[k];
    }
  }

  // A DG mass block contains only rows from its own element. Apply the same
  // local inverse to every patch-column coupling in that element's rows.
  mfem::Array<int> dofs;
  for (int element = 0; element < fes.GetNE(); ++element)
  {
    fes.GetElementDofs(element, dofs);
    const size_t row_patch = layout.patch_of_dof[static_cast<size_t>(dofs[0])];
    mfem::DenseMatrix local_mass(dofs.Size());
    for (int i = 0; i < dofs.Size(); ++i)
    {
      for (int j = 0; j < dofs.Size(); ++j)
      {
        local_mass(i, j) = mass(dofs[i], dofs[j]);
      }
    }
    mfem::DenseMatrixInverse inverse_mass(local_mass, true);
    for (size_t col_patch = 0; col_patch < layout.patches; ++col_patch)
    {
      auto& block_view = block_views[block_ids.index({row_patch, col_patch})];
      if (!block_view) { continue; }
      auto& block = *block_view;
      mfem::DenseMatrix local_operator(dofs.Size(),
                                       static_cast<int>(layout.patch_dofs));
      for (int i = 0; i < dofs.Size(); ++i)
      {
        const size_t row = layout.local_of_dof[static_cast<size_t>(dofs[i])];
        for (size_t col = 0; col < layout.patch_dofs; ++col)
        {
          local_operator(i, static_cast<int>(col)) = block({row, col});
        }
      }
      inverse_mass.Mult(local_operator);
      for (int i = 0; i < dofs.Size(); ++i)
      {
        const size_t row = layout.local_of_dof[static_cast<size_t>(dofs[i])];
        for (size_t col = 0; col < layout.patch_dofs; ++col)
        {
          block({row, col}) = local_operator(i, static_cast<int>(col));
        }
      }
    }
  }
  return result;
}

/** Store only coupled patch blocks as tensor-train matrices. */
struct BlockOperator
{
  BlockTrainMatrix blocks;
  boba::Matrix<boba::host_space, size_t> mask;
  size_t nonzero_blocks = 0;

  boba::BlockVector<Train> operator*(const BlockTrain& state) const
  {
    return boba::apply_masked(blocks, state, mask);
  }
};

inline BlockOperator compress_operator(
  const boba::BlockOperator<Matrix>& dense, const PatchLayout& layout)
{
  BlockOperator result{BlockTrainMatrix(layout.patches, layout.patches),
                       boba::Matrix<boba::host_space, size_t>(
                         {layout.patches, layout.patches}), 0};
  auto mask = result.mask.view();
  for (size_t row = 0; row < layout.patches; ++row)
  {
    for (size_t col = 0; col < layout.patches; ++col)
    {
      const auto& matrix = dense({row, col});
      if (matrix.rows() > 0 && boba::norm_frobenius(matrix) > 1.0e-13)
      {
        result.blocks({row, col}) = boba::compress_to_TensorTrainMatrix<2>(
          matrix, {layout.mode_size, layout.mode_size},
          {layout.mode_size, layout.mode_size}, 1.0e-12, 0.0);
        mask({row, col}) = 1;
        ++result.nonzero_blocks;
      }
      else
      {
        mask({row, col}) = 0;
      }
    }
  }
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

/** Diagnostics for the implicit block tensor-train time loop. */
struct ImplicitRunStats
{
  size_t steps = 0;
  size_t solve_attempts = 0;
  size_t retried_steps = 0;
  double max_relative_residual = 0.0;
  double runtime_seconds = 0.0;
};

/** Advance the coupled block system and observe each accepted time step. */
template<class Pulse, class Observer>
ImplicitRunStats run_implicit(const BlockOperator& spatial,
                              const PatchLayout& layout,
                              const BlockTrain& source,
                              BlockTrain& state,
                              tensor_fem::CheckedAMEnBlockSolver& solver,
                              tensor_fem::LinearImplicitMethod method,
                              double end_time, double max_dt, Pulse&& pulse,
                              Observer&& observe)
{
  ImplicitRunStats stats;
  double time = 0.0;
  const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
  while (time < end_time)
  {
    const double remaining = end_time - time;
    const double dt = std::min(max_dt, remaining);
    const auto start = std::chrono::steady_clock::now();
    const double stage_scale = method == tensor_fem::LinearImplicitMethod::sdirk2 ?
                               gamma * dt :
                               method == tensor_fem::LinearImplicitMethod::midpoint ?
                               0.5 * dt : dt;
    auto lhs = make_stage_operator(spatial, layout, stage_scale);
    bool retried = false;
    auto solve_stage = [&](BlockTrain rhs, const BlockTrain* guess)
    {
      tensor_fem::AMEnSolveDiagnostics diagnostics;
      auto answer = solver.solve(lhs.blocks, lhs.mask, std::move(rhs), guess,
                                 diagnostics);
      stats.solve_attempts += diagnostics.attempts;
      stats.max_relative_residual = std::max(stats.max_relative_residual,
                                              diagnostics.relative_residual);
      retried = retried || diagnostics.retried;
      return answer;
    };
    auto forcing_at = [&](double source_time)
    {
      return source * pulse(source_time);
    };
    const BlockTrain* first_guess = stats.steps == 0 ? nullptr : &state;
    if (method == tensor_fem::LinearImplicitMethod::sdirk2)
    {
      auto forcing_one = forcing_at(time + gamma * dt);
      auto rhs_one = state + forcing_one * (gamma * dt);
      auto stage_one = solve_stage(std::move(rhs_one), first_guess);
      auto update = spatial * stage_one;
      update += forcing_one;
      update *= (1.0 - gamma) * dt;
      auto rhs_two = state + update;
      rhs_two += forcing_at(time + dt) * (gamma * dt);
      state = solve_stage(std::move(rhs_two), &stage_one);
    }
    else
    {
      auto rhs = state;
      if (method == tensor_fem::LinearImplicitMethod::midpoint)
      {
        auto update = spatial * state;
        update *= 0.5 * dt;
        rhs += update;
      }
      const double forcing_time = method ==
        tensor_fem::LinearImplicitMethod::midpoint ? time + 0.5 * dt : time + dt;
      rhs += forcing_at(forcing_time) * dt;
      state = solve_stage(std::move(rhs), first_guess);
    }
    if (retried) { ++stats.retried_steps; }
    stats.runtime_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
    time = remaining <= max_dt ? end_time : time + dt;
    ++stats.steps;
    observe(time, stats.steps, state);
  }
  return stats;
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

/** The same smooth pulse shape used by the Cartesian advection example. */
inline double time_pulse(double time, double duration)
{
  if (time <= 0.0 || time >= duration) { return 0.0; }
  const double phase = time / duration;
  return std::exp(4.0 - 1.0 / (phase * (1.0 - phase)));
}

/** Line segments of the physical outer boundary, used for characteristics. */
struct BoundarySegments
{
  struct Segment { double x0, y0, x1, y1; };
  std::vector<Segment> segments;

  explicit BoundarySegments(const mfem::Mesh& mesh)
  {
    for (int edge = 0; edge < mesh.GetNBE(); ++edge)
    {
      mfem::Array<int> vertices;
      mesh.GetBdrElementVertices(edge, vertices);
      boba_always_assert_equal(vertices.Size(), 2,
                               "The star boundary must have straight edges.");
      const double* first = mesh.GetVertex(vertices[0]);
      const double* second = mesh.GetVertex(vertices[1]);
      segments.push_back({first[0], first[1], second[0], second[1]});
    }
  }

  /** Evaluate the uniform wall pulse at the backward characteristic's entry time. */
  double exact_solution(double x, double y, double time, double a, double b,
                        double duration) const
  {
    const double rx = -a, ry = -b;
    double travel = std::numeric_limits<double>::infinity();
    for (const auto& segment : segments)
    {
      const double sx = segment.x1 - segment.x0;
      const double sy = segment.y1 - segment.y0;
      const double denominator = rx * sy - ry * sx;
      if (std::abs(denominator) < 1.0e-12) { continue; }
      const double qx = segment.x0 - x;
      const double qy = segment.y0 - y;
      const double distance = (qx * sy - qy * sx) / denominator;
      const double fraction = (qx * ry - qy * rx) / denominator;
      if (distance > 1.0e-12 && distance < travel &&
          fraction >= -1.0e-10 && fraction <= 1.0 + 1.0e-10)
      {
        travel = distance;
      }
    }
    if (travel > time) { return 0.0; }
    return time_pulse(time - travel, duration);
  }
};

} // namespace star_advection
