// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_explicit.hpp"
#include "../../include/tensorfem/advection.hpp"

#include <cmath>

namespace advection_example
{

/**
 * @brief Compare both separable updates with the mass-inverted MFEM assembly.
 *
 * A fixed probe is converted between TensorFEM and MFEM ordering. The full
 * and tensor-train operators, including the boundary-function contribution,
 * must agree with the assembled reference. Returns the TT infinity-norm difference.
 */
inline double verify_factorized_operators(
  const mfem::FiniteElementSpace& fes,
  const mfem::SparseMatrix& mass_matrix,
  const mfem::SparseMatrix& assembled_advection,
  const tensor_fem::SeparableAdvectionOperator2D<space>& full_operator,
  const TrainMatrix& spatial_operator,
  const Train& source,
  const FullVector& source_vector,
  size_t elements, size_t order, double function_duration)
{
  const size_t total_dofs = static_cast<size_t>(fes.GetVSize());
  const size_t mode_size = elements * (order + 1);
  boba::Vector<boba::host_space, double> host_probe({total_dofs});
  auto probe_view = host_probe.view();
  for (size_t i = 0; i < total_dofs; ++i)
  {
    probe_view(i) = std::sin(0.17 * static_cast<double>(i + 1));
  }
  FullVector probe = host_probe;
  auto full_update = full_operator * probe;
  full_update += source_vector;
  auto probe_copy = probe;
  auto probe_mfem_boba = tensor_fem::tensorfem_ordering_to_mfem_ordering(
    probe_copy, elements, order + 1, elements);
  boba::Vector<boba::host_space, double> host_probe_mfem(probe_mfem_boba);
  mfem::Vector probe_mfem(static_cast<int>(total_dofs));
  auto probe_mfem_view = host_probe_mfem.const_view();
  for (size_t i = 0; i < total_dofs; ++i)
  {
    probe_mfem(static_cast<int>(i)) = probe_mfem_view(i);
  }
  mfem::Vector mfem_update(static_cast<int>(total_dofs));
  assembled_advection.Mult(probe_mfem, mfem_update);
  tensor_fem::apply_inverse_dg_mass_to_vector(fes, mass_matrix, mfem_update);
  auto mfem_update_boba = tensor_fem::vector_to_boba_vector(mfem_update);
  auto reference_update = tensor_fem::mfem_ordering_to_tensorfem_ordering(
    mfem_update_boba, elements, order + 1, elements);
  reference_update += source_vector;
  boba_always_assert(boba::norm_difference_inf(full_update, reference_update) < 1.0e-8,
                     "Separable full operator differs from MFEM assembly.");
  auto probe_train = boba::compress_to_TensorTrain<2>(
    boba::reshape<2>(probe, {mode_size, mode_size}),
    relative_tolerance, absolute_tolerance);
  auto time_function = [function_duration](double time)
  {
    return boundary_time_function(time, function_duration);
  };
  auto compressed_update = right_hand_side(
    spatial_operator, source, probe_train, 0.5 * function_duration, time_function);
  const double operator_error = boba::norm_difference_inf(
    reference_update, boba::flatten(compressed_update.decompress()));
  boba_always_assert(operator_error < 1.0e-8,
                     "Tensor train update differs from the assembled MFEM update.");
  return operator_error;
}

} // namespace advection_example
