// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/** @file test_tensor_fes_map.cpp
 *  @brief Check rectangular/reordered DG mappings and owned physical samples.
 *
 * Two adjacent bilinear DG quads provide an independent local-node reference
 * and coincident interface nodes with different values. Round trips use exact
 * integer data; 1e-14 permits floating-point coordinate transformation error.
 */

#include "../examples/common.hpp"

/** @brief Verify DOF permutations, physical node identity, and sample lifetime. */
int main()
{
   boba::init();
   bool check = true;
   std::vector<tensor_fem::FESNodalSample> samples;
   {
      auto mesh = mfem::Mesh::MakeCartesian2D(2, 1, mfem::Element::QUADRILATERAL);
      mfem::DG_FECollection fec(1, 2, mfem::BasisType::GaussLobatto);
      mfem::FiniteElementSpace fes(&mesh, &fec);
      mfem::Vector input(fes.GetNDofs());
      for (int element = 0; element < fes.GetNE(); ++element)
      {
         mfem::Array<int> dofs;
         fes.GetElementDofs(element, dofs);
         for (int node = 0; node < dofs.Size(); ++node)
         {
            input(dofs[node]) = 1.0 + 10.0 * element + node;
         }
      }

      // Rectangular logical ordering must pair each basis coordinate with its
      // element coordinate, independently of the MFEM local-node grouping.
      const tensor_fem::TensorFESMap rectangle(fes, {2, 1});
      const auto rectangular_values = tensor_fem::mfem_to_tensor_blocks(input, rectangle);
      boba::Vector<boba::host_space, double> host_rectangle = rectangular_values(0);
      const std::array<double, 8> expected{1, 2, 11, 12, 3, 4, 13, 14};
      double error = 0.0;
      for (size_t i = 0; i < expected.size(); ++i)
      {
         error = std::max(error, std::abs(host_rectangle.const_view()(i) - expected[i]));
      }
      pass_or_fail(check, error, 1.0e-14);
      auto gf = tensor_fem::make_gf_2d(fes, rectangle,
         boba::reshape<2>(rectangular_values(0), {4, 2}));
      gf -= input;
      pass_or_fail(check, gf.Normlinf(), 1.0e-14);

      // Explicit membership reverses the two blocks; GetElementDofs supplies
      // the independent reference so an incorrect gather/scatter pair cannot pass.
      const tensor_fem::TensorFESMap reordered(fes, {1, 1},
         std::vector<std::vector<int>>{{1}, {0}});
      const auto values = tensor_fem::mfem_to_tensor_blocks(input, reordered);
      bool correct_membership = true;
      for (size_t block = 0; block < 2; ++block)
      {
         mfem::Array<int> dofs;
         fes.GetElementDofs(static_cast<int>(1 - block), dofs);
         for (int node = 0; node < dofs.Size(); ++node)
         {
            correct_membership = correct_membership &&
               reordered.to_mfem[block][static_cast<size_t>(node)] == dofs[node];
         }
      }
      pass_or_fail_bool(check, correct_membership);
      auto recovered = tensor_fem::tensor_blocks_to_mfem(values, reordered);
      recovered -= input;
      pass_or_fail(check, recovered.Normlinf(), 1.0e-14);

      boba::BlockVector<boba::Vector<boba::host_space, double>> host_values(2);
      for (size_t block = 0; block < 2; ++block) { host_values(block) = values(block); }
      /** @brief Return each mapped nodal value and twice that value, without mutation. */
      auto value_at = [&](size_t block, size_t tensor_dof, size_t component)
      {
         return (1.0 + component) * host_values(block).const_view()(tensor_dof);
      };
      samples = tensor_fem::sample_fes_nodes(fes, reordered, 2, value_at);
   }

   // All source objects are destroyed. Coordinates follow the two unit-height
   // half-width quads; interface nodes at (0.5, 0) must remain separate samples.
   pass_or_fail_bool(check, samples.size() == 8);
   size_t interface_nodes = 0;
   double interface_sum = 0.0;
   double error = 0.0;
   const boba::Multiindexer<2> basis_indices({2, 2});
   for (const auto& sample : samples)
   {
      const auto& node = sample.location;
      const auto [li, lj] = basis_indices.multiindex(static_cast<size_t>(node.local_node));
      const double expected_value = 1.0 + 10.0 * node.element + node.local_node;
      error = std::max(error, std::abs(sample.values[0] - expected_value));
      error = std::max(error, std::abs(sample.values[1] - 2.0 * expected_value));
      error = std::max(error, std::abs(sample.point[0] - 0.5 * (node.element + li)));
      error = std::max(error, std::abs(sample.point[1] - lj));
      if (std::abs(sample.point[0] - 0.5) < 1.0e-14 && std::abs(sample.point[1]) < 1.0e-14)
      {
         ++interface_nodes;
         interface_sum += sample.values[0]; // Left value 2, right value 11.
      }
   }
   pass_or_fail(check, error, 1.0e-14);
   pass_or_fail_bool(check, interface_nodes == 2);
   pass_or_fail(check, interface_sum - 13.0, 1.0e-14);
   boba::finalize();
   return final_check(check);
}
