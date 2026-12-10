// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

/** @file tensor_fes_map.hpp
 *  @brief Owned tensor/FE DOF mappings and physical sampling for nodal DG quads.
 */

#include "boba.hpp"
#include "mfem.hpp"
#include <array>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

namespace tensor_fem
{

/** @brief Locate a scalar FE DOF within a tensor block and its element. */
struct TensorFESDof
{
   size_t block = 0;
   size_t tensor_dof = 0;
   int element = -1;
   int local_node = -1;
};

/**
 * @brief Own a bijection between tensor blocks and scalar nodal DG quad DOFs.
 *
 * Each tensor axis pairs its local basis index with its logical element index:
 * `(li, ei, lj, ej)`, with the first index fastest. Elements in each supplied
 * block are listed x-fastest. Logical dimensions and block membership are
 * supplied by the caller, not inferred from physical coordinates. All elements
 * must have the same tensor-product nodal basis and value mapping.
 *
 * The map borrows no mesh or FE data. Rebuild it after changing the mesh or FE
 * space; conversions and sampling require the same unmodified FE DOF numbering.
 * Use `mfem_to_tensor_blocks` to gather values, `make_gf_2d(fes, map, values)`
 * to restore a grid function, and `sample_fes_nodes` with a host component
 * callback to obtain physical samples. Construct once and reuse for fields
 * on the same FE space. Omit explicit membership for contiguous blocks.
 */
struct TensorFESMap
{
   std::array<size_t, 2> element_shape;
   std::array<size_t, 2> tensor_shape;
   size_t basis_size;
   std::vector<std::vector<int>> to_mfem; ///< Tensor-local index to global FE DOF.
   std::vector<TensorFESDof> from_mfem;   ///< Global FE DOF to tensor and node IDs.

   /**
    * @brief Build a map from explicit equal-sized block membership.
    * @param fes Scalar nodal DG quadrilateral space.
    * @param shape Positive logical element dimensions within each block.
    * @param elements_by_block Disjoint, complete element lists, x-fastest.
    * @note Rejects missing/duplicate elements or DOFs and nonuniform bases.
    */
   TensorFESMap(const mfem::FiniteElementSpace& fes,
                std::array<size_t, 2> shape,
                const std::vector<std::vector<int>>& elements_by_block)
      : element_shape(shape), tensor_shape{}, basis_size(0)
   {
      boba_always_assert(shape[0] > 0 && shape[1] > 0 &&
                         !elements_by_block.empty(), "Empty logical block layout.");
      boba_always_assert(fes.GetMesh()->Dimension() == 2 && fes.GetVDim() == 1 &&
         fes.FEColl()->GetContType() == mfem::FiniteElementCollection::DISCONTINUOUS,
         "TensorFESMap requires a scalar 2D DG space.");
      const boba::Multiindexer<2> element_indices({shape[0], shape[1]});
      const size_t elements_per_block = element_indices.size();
      boba_always_assert_equal(elements_per_block * elements_by_block.size(),
         static_cast<size_t>(fes.GetNE()), "Blocks must cover all mesh elements.");
      const auto* first_fe = dynamic_cast<const mfem::NodalTensorFiniteElement*>(fes.GetFE(0));
      boba_always_assert(first_fe != nullptr, "Expected a tensor-product nodal basis.");
      basis_size = static_cast<size_t>(std::sqrt(first_fe->GetDof()));
      tensor_shape = {basis_size * shape[0], basis_size * shape[1]};
      const boba::Multiindexer<2> basis_indices({basis_size, basis_size});
      const boba::Multiindexer<4> tensor_indices({basis_size, shape[0], basis_size, shape[1]});
      to_mfem.assign(elements_by_block.size(), std::vector<int>(tensor_indices.size(), -1));
      from_mfem.resize(static_cast<size_t>(fes.GetNDofs()));
      std::vector<bool> seen_elements(static_cast<size_t>(fes.GetNE()), false);
      for (size_t block = 0; block < elements_by_block.size(); ++block)
      {
         const auto& elements = elements_by_block[block];
         boba_always_assert_equal(elements.size(), elements_per_block,
                                  "Unexpected element count in a block.");
         for (size_t e = 0; e < elements.size(); ++e)
         {
            const auto [ei, ej] = element_indices.multiindex(e);
            const int element = elements[e];
            boba_always_assert(element >= 0 && element < fes.GetNE(),
                               "Invalid block element index.");
            boba_always_assert(!seen_elements[static_cast<size_t>(element)],
                               "An element belongs to more than one block.");
            seen_elements[static_cast<size_t>(element)] = true;
            const auto* fe = dynamic_cast<const mfem::NodalTensorFiniteElement*>(fes.GetFE(element));
            boba_always_assert(fe != nullptr && fe->GetGeomType() == mfem::Geometry::SQUARE &&
               fe->GetMapType() == mfem::FiniteElement::VALUE &&
               fe->GetOrder() == first_fe->GetOrder() &&
               fe->GetBasisType() == first_fe->GetBasisType() &&
               !fe->GetBasis1D().IsIntegratedType() &&
               static_cast<size_t>(fe->GetDof()) == basis_indices.size() &&
               fe->GetNodes().GetNPoints() == fe->GetDof(),
               "Expected uniform value-mapped nodal DG quadrilaterals.");
            mfem::Array<int> dofs;
            fes.GetElementDofs(element, dofs);
            boba_always_assert_equal(dofs.Size(), fe->GetDof(), "Unexpected element DOF count.");
            const auto& lex_to_local = fe->GetDofMap();
            for (size_t node = 0; node < basis_indices.size(); ++node)
            {
               const auto [li, lj] = basis_indices.multiindex(node);
               const int local = lex_to_local.Size() == 0 ? static_cast<int>(node)
                                                         : lex_to_local[static_cast<int>(node)];
               const int global = dofs[local];
               boba_always_assert(global >= 0 && global < fes.GetNDofs(),
                                  "Unexpected signed or invalid DG DOF.");
               auto& location = from_mfem[static_cast<size_t>(global)];
               boba_always_assert(location.element == -1, "A DG DOF was assigned twice.");
               const size_t tensor_dof = tensor_indices.index({li, ei, lj, ej});
               to_mfem[block][tensor_dof] = global;
               location = {block, tensor_dof, element, local};
            }
         }
      }
      for (const auto& location : from_mfem)
      {
         boba_always_assert(location.element >= 0, "Every FE DOF must be mapped.");
      }
   }

   /** @brief Build equal-sized blocks from contiguous x-fastest mesh elements. */
   TensorFESMap(const mfem::FiniteElementSpace& fes,
                std::array<size_t, 2> shape, size_t blocks = 1)
      : TensorFESMap(fes, shape, contiguous_elements(fes, shape, blocks))
   {}

   /** @brief Infer the legacy square-block layout and validate polynomial order. */
   static TensorFESMap square(const mfem::FiniteElementSpace& fes,
                              size_t order, size_t blocks = 1)
   {
      boba_always_assert(blocks > 0, "At least one tensor block is required.");
      const size_t side = static_cast<size_t>(std::sqrt(fes.GetNE() / blocks));
      TensorFESMap map(fes, {side, side}, blocks);
      boba_always_assert_equal(map.basis_size, order + 1, "Unexpected FE polynomial order.");
      return map;
   }

private:
   /** @brief Produce complete contiguous element lists for a valid block shape. */
   static std::vector<std::vector<int>> contiguous_elements(
      const mfem::FiniteElementSpace& fes, std::array<size_t, 2> shape, size_t blocks)
   {
      const size_t count = shape[0] * shape[1];
      boba_always_assert(blocks > 0 && shape[0] > 0 && shape[1] > 0 &&
         count * blocks == static_cast<size_t>(fes.GetNE()), "Invalid contiguous block layout.");
      const boba::Multiindexer<2> element_indices({count, blocks});
      std::vector<std::vector<int>> elements(blocks, std::vector<int>(count));
      for (size_t block = 0; block < blocks; ++block)
      {
         std::iota(elements[block].begin(), elements[block].end(),
                   static_cast<int>(element_indices.index({0, block})));
      }
      return elements;
   }
};

/**
 * @brief Gather an MFEM-ordered scalar vector into owned tensor-local blocks.
 * @tparam Space Output execution space; defaults to BoBa's default space.
 * @note MFEM data are read on the host, then copied to Space if necessary.
 */
template<boba::execution_space Space = boba::default_execution_space>
boba::BlockVector<boba::Vector<Space, double>> mfem_to_tensor_blocks(
   const mfem::Vector& input, const TensorFESMap& map)
{
   boba_always_assert_equal(static_cast<size_t>(input.Size()), map.from_mfem.size(),
                            "Vector size does not match the FE map.");
   const auto* mfem_values = input.HostRead();
   boba::BlockVector<boba::Vector<Space, double>> result(map.to_mfem.size());
   for (size_t block = 0; block < map.to_mfem.size(); ++block)
   {
      boba::Vector<boba::host_space, double> values({map.to_mfem[block].size()});
      auto view = values.view();
      for (size_t i = 0; i < values.size(); ++i) { view(i) = mfem_values[map.to_mfem[block][i]]; }
      result(block) = values;
   }
   return result;
}

/** @brief Scatter tensor-local block vectors into an owned host MFEM vector. */
template<boba::execution_space Space>
mfem::Vector tensor_blocks_to_mfem(
   const boba::BlockVector<boba::Vector<Space, double>>& input, const TensorFESMap& map)
{
   boba_always_assert_equal(input.block_size, map.to_mfem.size(), "Unexpected tensor block count.");
   mfem::Vector result(static_cast<int>(map.from_mfem.size()));
   for (size_t block = 0; block < map.to_mfem.size(); ++block)
   {
      const boba::Vector<boba::host_space, double> values = input(block);
      boba_always_assert_equal(values.size(), map.to_mfem[block].size(), "Unexpected tensor block size.");
      auto view = values.const_view();
      for (size_t i = 0; i < values.size(); ++i) { result(map.to_mfem[block][i]) = view(i); }
   }
   return result;
}

/** @brief Owned coordinates and field components at one distinct DG node. */
struct FESNodalSample
{
   std::vector<double> point;  ///< Coordinates in the mesh's embedding dimension.
   std::vector<double> values;
   int mfem_dof;
   TensorFESDof location;
};

/**
 * @brief Sample mapped FE nodes, retaining distinct coincident DG nodes.
 * @param fes Same unmodified FE space used to build map.
 * @param map Tensor/FE map, independent of physical coordinate ordering.
 * @param components Positive number of field components at each node.
 * @param value_at Host callback `(block, tensor_dof, component)` returning a value.
 * @return Samples in global FE DOF order, owning all coordinates and values.
 * @note Callbacks supply nodal values, not quadrature evaluations. The output
 *       remains valid after the mesh, FE space, map, and field are destroyed.
 */
template<class ValueAt>
std::vector<FESNodalSample> sample_fes_nodes(
   const mfem::FiniteElementSpace& fes, const TensorFESMap& map,
   size_t components, ValueAt&& value_at)
{
   boba_always_assert(components > 0, "At least one sampled component is required.");
   boba_always_assert_equal(static_cast<size_t>(fes.GetNDofs()), map.from_mfem.size(),
                            "FE space no longer matches the map.");
   std::vector<FESNodalSample> samples;
   samples.reserve(map.from_mfem.size());
   mfem::Vector point(fes.GetMesh()->SpaceDimension());
   for (size_t dof = 0; dof < map.from_mfem.size(); ++dof)
   {
      const auto& location = map.from_mfem[dof];
      const auto& node = fes.GetFE(location.element)->GetNodes().IntPoint(location.local_node);
      fes.GetMesh()->GetElementTransformation(location.element)->Transform(node, point);
      FESNodalSample sample{{point.GetData(), point.GetData() + point.Size()},
                           std::vector<double>(components), static_cast<int>(dof), location};
      for (size_t component = 0; component < components; ++component)
      {
         sample.values[component] = value_at(location.block, location.tensor_dof, component);
      }
      samples.push_back(std::move(sample));
   }
   return samples;
}

} // namespace tensor_fem
