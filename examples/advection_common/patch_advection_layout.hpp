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
    boba_always_assert(patches > 0, "The mesh has no NURBS patches.");
    boba_always_assert_equal(elements_per_patch * patches,
                             static_cast<size_t>(mesh.GetNE()),
                             "Each patch must have the same square element grid.");
    boba_always_assert_equal(patch_dofs * patches,
                             static_cast<size_t>(fes.GetVSize()),
                             "The DG space must have disjoint patch degrees of freedom.");
    boba_always_assert(mesh.NURBSext != nullptr,
                       "Build the patch layout before converting NURBS geometry.");
    // Rebuild membership from the current elements. MFEM's cached patch lists
    // can retain entries from earlier refinement levels.
    std::vector<std::vector<int>> elements_by_patch(patches);
    for (int element = 0; element < mesh.GetNE(); ++element)
    {
      const int patch = mesh.NURBSext->GetElementPatch(element);
      boba_always_assert(patch >= 0 && static_cast<size_t>(patch) < patches,
                         "An element has invalid NURBS patch membership.");
      elements_by_patch[static_cast<size_t>(patch)].push_back(element);
    }
    // MFEM lists each patch's elements with the first coordinate fastest.
    // Pair each basis coordinate with its element coordinate in a tensor mode.
    const boba::Multiindexer<2> patch_elements({side, side});
    const boba::Multiindexer<2> element_dofs({basis, basis});
    const boba::Multiindexer<4> tensor_dofs({basis, side, basis, side});
    for (size_t patch = 0; patch < patches; ++patch)
    {
      const auto& elements = elements_by_patch[patch];
      boba_always_assert_equal(elements.size(),
                               elements_per_patch,
                               "Each patch must have the same element count.");
      for (size_t local_element = 0; local_element < elements_per_patch;
           ++local_element)
      {
        const auto [ei, ej] = patch_elements.multiindex(local_element);
        const int element = elements[local_element];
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
    boba::Vector<boba::default_execution_space, double> values = input(patch);
    result(patch) = boba::compress_to_TensorTrain<2>(
      boba::reshape<2>(values, {layout.mode_size, layout.mode_size}),
      1.0e-12, 0.0);
  }
  return result;
}

} // namespace patch_advection
