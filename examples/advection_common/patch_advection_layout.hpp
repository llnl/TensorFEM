// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "../../include/tensorfem/advection.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace patch_advection
{
using Vector = boba::Vector<boba::host_space, double>;
using Matrix = boba::Matrix<boba::host_space, double>;
using Train = boba::TensorTrain<2, boba::default_execution_space, double>;
using TrainMatrix = boba::TensorTrainMatrix<2, boba::default_execution_space, double>;
using BlockTrain = boba::BlockVector<Train>;
using BlockTrainMatrix = boba::BlockOperator<TrainMatrix>;

/** @brief Describe equal square NURBS patches and their shared tensor/FE map. */
struct PatchLayout
{
  tensor_fem::TensorFESMap dof_map;
  size_t patches;
  size_t side;
  size_t basis;
  size_t mode_size;
  size_t patch_dofs;
  size_t elements_per_patch;

  /** @brief Build current NURBS membership before converting the mesh geometry. */
  PatchLayout(const mfem::Mesh& mesh, const mfem::FiniteElementSpace& fes,
              size_t order, size_t patch_count)
    : dof_map(make_map(mesh, fes, order, patch_count)),
      patches(dof_map.to_mfem.size()), side(dof_map.element_shape[0]),
      basis(dof_map.basis_size), mode_size(dof_map.tensor_shape[0]),
      patch_dofs(mode_size * mode_size), elements_per_patch(side * side)
  {}

private:
  /** @brief Extract current x-fastest patch membership and validate the DG map. */
  static tensor_fem::TensorFESMap make_map(
    const mfem::Mesh& mesh, const mfem::FiniteElementSpace& fes,
    size_t order, size_t patches)
  {
    boba_always_assert(patches > 0 && mesh.NURBSext != nullptr,
                       "Build the layout on a mesh with NURBS patches.");
    const size_t side = static_cast<size_t>(std::sqrt(mesh.GetNE() / patches));
    // Cached MFEM patch lists can retain elements from earlier refinements.
    std::vector<std::vector<int>> elements_by_patch(patches);
    for (int element = 0; element < mesh.GetNE(); ++element)
    {
      const int patch = mesh.NURBSext->GetElementPatch(element);
      boba_always_assert(patch >= 0 && static_cast<size_t>(patch) < patches,
                         "An element has invalid NURBS patch membership.");
      elements_by_patch[static_cast<size_t>(patch)].push_back(element);
    }
    tensor_fem::TensorFESMap map(fes, {side, side}, elements_by_patch);
    boba_always_assert_equal(map.basis_size, order + 1, "Unexpected DG polynomial order.");
    return map;
  }
};

/** @brief Gather an MFEM vector into owned host tensor-product patch vectors. */
inline boba::BlockVector<Vector> split_vector(const mfem::Vector& input,
                                             const PatchLayout& layout)
{
  return tensor_fem::mfem_to_tensor_blocks<boba::host_space>(input, layout.dof_map);
}

/** @brief Scatter patch vectors to a host BoBa vector in global FE DOF order. */
inline Vector join_vector(const boba::BlockVector<Vector>& input,
                          const PatchLayout& layout)
{
  const auto values = tensor_fem::tensor_blocks_to_mfem(input, layout.dof_map);
  Vector result({static_cast<size_t>(values.Size())});
  std::copy(values.GetData(), values.GetData() + values.Size(), result.data());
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
    boba::Vector<boba::default_execution_space, double> values = input(patch);
    result(patch) = boba::compress_to_TensorTrain<2>(
      boba::reshape<2>(values, {layout.mode_size, layout.mode_size}),
      1.0e-12, 0.0);
  }
  return result;
}

} // namespace patch_advection
