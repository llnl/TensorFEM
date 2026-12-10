// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/** @file test_fes_quadrature_map.cpp
 * @brief Check FE evaluation, weighted loads, and dense/TT coefficient assembly.
 *
 * Two unequal P1 DG elements check physical weights and element-local ordering.
 * Linear fields have exact nodal interpolation; independent MFEM shape integrals
 * supply load and mass references. A nonleading spatial mode checks that other
 * modes retain their order and become diagonal channels in coefficient matrices.
 * The 1e-12 bound allows double roundoff and TT truncation on this small problem.
 */

#include "../examples/common.hpp"

/** @brief Compare shared FE operations with analytic values and MFEM integrals. */
int main()
{
   boba::init();
   bool check = true;
   using HostTensor = boba::Tensor<2, boba::host_space, double>;
   using Tensor = boba::Tensor<2, boba::default_execution_space, double>;
   using Train = boba::TensorTrain<2, boba::default_execution_space, double>;
   auto mesh = mfem::Mesh::MakeCartesian1D(2);
   mesh.GetVertex(1)[0] = 0.3;
   mfem::DG_FECollection fec(1, 1, mfem::BasisType::GaussLobatto);
   mfem::FiniteElementSpace fes(&mesh, &fec);
   const auto& rule = mfem::IntRules.Get(mfem::Geometry::SEGMENT, 4);
   const tensor_fem::FESQuadratureMap map(fes, rule);
   const size_t nq = static_cast<size_t>(rule.GetNPoints());
   const size_t nd = static_cast<size_t>(fes.GetFE(0)->GetDof());
   const size_t ne = static_cast<size_t>(fes.GetNE());
   const boba::Multiindexer<2> dof_indices({nd, ne}), quad_indices({nq, ne});
   const boba::Multiindexer<2> channel_dof_indices({2, dof_indices.size()});
   HostTensor nodal({2, dof_indices.size()}), expected_quad({2, quad_indices.size()});
   HostTensor coefficient(expected_quad.sizes()), expected_load(nodal.sizes());
   boba::Matrix<boba::host_space, double> expected_mass(
      {channel_dof_indices.size(), channel_dof_indices.size()});
   expected_load.fill_with_zeros();
   expected_mass.fill_with_zeros();
   auto nodes = nodal.view();
   auto evaluated = expected_quad.view();
   auto sigma = coefficient.view();
   auto load = expected_load.view();
   auto mass = expected_mass.view();
   mfem::Vector point(1), shape(static_cast<int>(nd));
   for (int element = 0; element < fes.GetNE(); ++element)
   {
      const auto* fe = fes.GetFE(element);
      auto* transformation = mesh.GetElementTransformation(element);
      const size_t element_idx = static_cast<size_t>(element);
      for (size_t node = 0; node < nd; ++node)
      {
         transformation->Transform(fe->GetNodes().IntPoint(static_cast<int>(node)), point);
         for (size_t channel = 0; channel < 2; ++channel)
         {
            nodes({channel, dof_indices.index({node, element_idx})}) =
               (1.0 + channel) * (1.0 + 2.0 * point(0));
         }
      }
      for (size_t q = 0; q < nq; ++q)
      {
         const auto& ip = rule.IntPoint(static_cast<int>(q));
         transformation->SetIntPoint(&ip);
         transformation->Transform(ip, point);
         fe->CalcShape(ip, shape);
         const double weight = ip.weight * transformation->Weight();
         const size_t quad = quad_indices.index({q, element_idx});
         for (size_t channel = 0; channel < 2; ++channel)
         {
            const double value = (1.0 + channel) * (1.0 + 2.0 * point(0));
            const double c = 1.0 + channel * point(0); // Constant and varying coefficients.
            evaluated({channel, quad}) = value;
            sigma({channel, quad}) = c;
            for (size_t i = 0; i < nd; ++i)
            {
               const size_t dof_i = dof_indices.index({i, element_idx});
               const size_t row = channel_dof_indices.index({channel, dof_i});
               load({channel, dof_i}) += weight * shape(static_cast<int>(i)) * value;
               for (size_t j = 0; j < nd; ++j)
               {
                  const size_t dof_j = dof_indices.index({j, element_idx});
                  const size_t col = channel_dof_indices.index({channel, dof_j});
                  mass({row, col}) +=
                     weight * c * shape(static_cast<int>(i)) * shape(static_cast<int>(j));
               }
            }
         }
      }
   }

   Tensor field = nodal, quad_reference = expected_quad, load_reference = expected_load;
   Train train(field.sizes());
   train.compress(field);
   const auto dense_quad = map.evaluate(field, 1);
   const auto tt_quad = map.evaluate(train, 1);
   pass_or_fail(check, boba::norm_difference_frobenius(dense_quad, quad_reference), 1.0e-12);
   pass_or_fail(check, boba::norm_difference_frobenius(tt_quad.decompress(), quad_reference), 1.0e-12);
   pass_or_fail(check, boba::norm_difference_frobenius(map.weighted_load(dense_quad, 1), load_reference), 1.0e-12);
   pass_or_fail(check, boba::norm_difference_frobenius(map.weighted_load(tt_quad, 1).decompress(), load_reference), 1.0e-12);
   pass_or_fail_bool(check, tt_quad.ranks() == train.ranks());

   Tensor coefficients = coefficient;
   Train coefficient_tt(coefficients.sizes());
   coefficient_tt.compress(coefficients);
   const auto assembled = map.coefficient_matrix(coefficient_tt, 1);
   boba::Matrix<boba::default_execution_space, double> mass_reference = expected_mass;
   pass_or_fail(check, boba::norm_difference_frobenius(assembled.decompress(), mass_reference), 1.0e-12);
   for (size_t channel = 0; channel < 2; ++channel)
   {
      boba::Vector<boba::host_space, double> values({quad_indices.size()});
      boba::Matrix<boba::host_space, double> reference({dof_indices.size(), dof_indices.size()});
      for (size_t q = 0; q < quad_indices.size(); ++q) { values.view()(q) = sigma({channel, q}); }
      for (size_t i = 0; i < dof_indices.size(); ++i)
      {
         for (size_t j = 0; j < dof_indices.size(); ++j)
         {
            reference.view()({i, j}) = mass({channel_dof_indices.index({channel, i}),
                                           channel_dof_indices.index({channel, j})});
         }
      }
      boba::Vector<boba::default_execution_space, double> input = values;
      boba::Matrix<boba::default_execution_space, double> expected = reference;
      pass_or_fail(check, boba::norm_difference_frobenius(map.coefficient_matrix(input), expected), 1.0e-12);
   }
   boba::finalize();
   return final_check(check);
}
