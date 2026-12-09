// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

/**
 * @file advection.hpp
 * @brief DG advection assembly, inflow vectors, and separable update operators.
 */

#include "tensor_fem.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace tensor_fem
{

/**
 * @brief Assemble the MFEM linear form for inflow boundary conditions.
 *
 * The direction field is supplied as an MFEM vector coefficient and the inflow
 * data as an MFEM scalar coefficient.
 *
 * MFEM's BoundaryFlowIntegrator assembles
 * `alpha / 2 * <(u . n) f, w> - beta * <abs(u . n) f, w>`, where `f` and `u`
 * are the supplied scalar and vector coefficients and `w` is the scalar test
 * function. The linear form for this DG discretization is obtained with
 * `alpha = -1` and `beta = -0.5`.
 *
 * @tparam velocity_coeff_t MFEM-compatible vector coefficient type.
 * @tparam inflow_coeff_t MFEM-compatible scalar coefficient type.
 * @param fes Finite element space for the linear form.
 * @param vfc Velocity or direction coefficient.
 * @param inflow_coeff Prescribed boundary condition.
 * @return Assembled MFEM right-hand-side vector.
 */
template<typename velocity_coeff_t, typename inflow_coeff_t>
mfem::Vector inflow_boundary_vector_core(
    mfem::FiniteElementSpace& fes,
    velocity_coeff_t& vfc,
    inflow_coeff_t& inflow_coeff)
{
   checkpoint();
   mfem::LinearForm inflow_rhs(&fes);

   // BoundaryFlowIntegrator coefficients for the DG inflow contribution.
   checkpoint();
   inflow_rhs.AddBdrFaceIntegrator(
      new mfem::BoundaryFlowIntegrator(
         inflow_coeff,
         vfc,
         -1.0,
         -0.5));

   checkpoint();
   inflow_rhs.Assemble();

   checkpoint();
   return inflow_rhs;
}

/**
 * @brief Build a 1D BoBa inflow boundary vector from callable coefficients.
 *
 * @param fes Finite element space for the boundary linear form.
 * @param inflow_function Callable evaluated as `inflow_function(x)`.
 * @param velocity_A Callable evaluated as the 1D velocity component `A(x)`.
 * @return BoBa vector containing the assembled inflow boundary contribution.
 */
template<typename inflow_functionlike_t, typename velocity_A_t>
::boba::Vector<space, double> make_inflow_boundary_vector_1d(
   mfem::FiniteElementSpace& fes,
   const inflow_functionlike_t& inflow_function,
   const velocity_A_t& velocity_A)
{
   checkpoint();
   auto inflow_lambda = [=](const mfem::Vector& x) -> double
   {
      return inflow_function(x(0));
   };

   mfem::FunctionCoefficient inflow_fc(inflow_lambda);

   checkpoint();
   auto velocity_lambda = [=](const mfem::Vector& x, mfem::Vector& y) -> void
   {
      y(0) = velocity_A(x(0));
   };

   mfem::VectorFunctionCoefficient vfc(1, velocity_lambda);

   checkpoint();
   auto mfem_rhs = inflow_boundary_vector_core(fes, vfc, inflow_fc);

   checkpoint();
   return vector_to_boba_vector(mfem_rhs);
}

/**
 * @brief Build a 2D BoBa inflow boundary vector in TensorFEM ordering.
 *
 * The MFEM linear form is assembled first, copied to BoBa, and then permuted
 * from MFEM ordering to TensorFEM ordering.
 *
 * @param fes Finite element space for the boundary linear form.
 * @param inflow_function Callable evaluated as `inflow_function(x, y)`.
 * @param velocity_A Callable evaluated as the x velocity component `A(x, y)`.
 * @param velocity_B Callable evaluated as the y velocity component `B(x, y)`.
 * @param feOrder Polynomial order of the finite element basis.
 * @param Nx Number of elements in the first logical direction.
 * @param Ny Number of elements in the second logical direction.
 * @return BoBa vector containing the assembled inflow boundary contribution.
 */
template<typename inflow_functionlike_t, typename velocity_A_t, typename velocity_B_t>
::boba::Vector<space, double> make_inflow_boundary_vector_2d(
   mfem::FiniteElementSpace& fes,
   const inflow_functionlike_t& inflow_function,
   const velocity_A_t& velocity_A,
   const velocity_B_t& velocity_B,
   size_t feOrder,
   size_t Nx,
   size_t Ny)
{
   checkpoint();
   auto inflow_lambda = [=](const mfem::Vector& x) -> double
   {
      return inflow_function(x(0), x(1));
   };
   mfem::FunctionCoefficient inflow_fc(inflow_lambda);

   checkpoint();
   auto velocity_lambda = [=](const mfem::Vector& x, mfem::Vector& y) -> void
   {
      y(0) = velocity_A(x(0), x(1));
      y(1) = velocity_B(x(0), x(1));
   };

   mfem::VectorFunctionCoefficient vfc(2, velocity_lambda);

   checkpoint();
   auto mfem_rhs = inflow_boundary_vector_core(fes, vfc, inflow_fc);

   checkpoint();
   auto boba_rhs_mfem_ordering = vector_to_boba_vector(mfem_rhs);

   checkpoint();
   auto basis_size = feOrder + 1_z;

   return mfem_ordering_to_tensorfem_ordering(
      boba_rhs_mfem_ordering,
      Nx,
      basis_size,
      Ny);
}

/**
 * @brief Assemble the MFEM first order derivative operator with domain and face terms.
 *
 * The operator includes the domain convection contribution plus interior and
 * boundary DG trace contributions using the supplied vector coefficient.
 *
 * MFEM's ConvectionIntegrator assembles terms of the form
 * `alpha * (Q . grad u, v)`, where `u` and `v` are the trial and test
 * variables and `Q = vfc`.
 *
 * MFEM's DGTraceIntegrator assembles terms of the form
 * `alpha * <rho_u (u . n) {v}, [w]> + beta * <rho_u abs(u . n) [v], [w]>`.
 * Here `u` and `v` are the trial and test variables and `rho` and `u` are the
 * supplied scalar and vector coefficients. The average value on a face is
 * `{v} = (v_1 + v_2) / 2`, and the jump is `[v] = v_1 - v_2` for the face
 * between elements 1 and 2. For boundary elements, `v_2 = 0`. The vector
 * coefficient `u` is assumed continuous across faces; when a scalar coefficient
 * `rho` is supplied, it is assumed discontinuous. The integrator uses the
 * upwind value `rho_u`, taken from the side into which the vector coefficient
 * `u` points. TensorFEM uses `rho_u = 1`.
 *
 * @tparam coeff_t MFEM-compatible vector coefficient type.
 * @param fes Finite element space for the bilinear form.
 * @param vfc Velocity or direction coefficient.
 * @param assembly_level Optional MFEM assembly level. If omitted, use FULL
 * above 1D and MFEM's default in 1D. FULL and LEGACY produce sparse matrices.
 * @return Sparse matrix owned by the finalized MFEM bilinear form result.
 */
template<typename coeff_t>
mfem::SparseMatrix L_matrix_core(
   mfem::FiniteElementSpace& fes,
   coeff_t& vfc,
   std::optional<mfem::AssemblyLevel> assembly_level = std::nullopt)
{
   checkpoint();
   checkpoint();
   mfem::BilinearForm L_operator(&fes);
   if(assembly_level)
   {
      L_operator.SetAssemblyLevel(*assembly_level);
   }
   else if(fes.GetMesh()->Dimension() > 1)
   {
      L_operator.SetAssemblyLevel(mfem::AssemblyLevel::FULL);
   }
   checkpoint();

   // Domain term: alpha * (Q . grad u, v), with Q = vfc.
   {
      double alpha = -1.0;
      L_operator.AddDomainIntegrator(new mfem::TransposeIntegrator(new mfem::ConvectionIntegrator(vfc, alpha), 0));
   }
   checkpoint();

   // Interior-face term:
   // <(u . n) {v}, [w]> + 0.5 * <abs(u . n) [v], [w]>.
   {
      double alpha = 1.0;
      double beta = 0.5;
      L_operator.AddInteriorFaceIntegrator(new mfem::DGTraceIntegrator(vfc, alpha, beta));
   }
   checkpoint();

   // Boundary-face term uses the same upwind trace form as the interior faces.
   {
      double alpha = 1.0;
      double beta = 0.5;
      L_operator.AddBdrFaceIntegrator(new mfem::DGTraceIntegrator(vfc, alpha, beta));
   }

   checkpoint();
   L_operator.Assemble();
   checkpoint();
   L_operator.Finalize();
   checkpoint();

   return L_operator.SpMat();
}

/**
 * @brief Assemble a 1D first order derivative matrix with coefficient `A(x)`.
 *
 * The resulting operator represents the x-direction contribution of a first derivative operator
 * and is returned as a full BoBa matrix.
 *
 * @param fes Finite element space for the operator.
 * @param function_A Callable evaluated as `A(x)`.
 * @param feOrder Polynomial order of the finite element basis.
 * @param Nx Number of elements in the logical direction.
 * @param assembly_level Optional MFEM assembly level; defaults to MFEM's
 * default in 1D.
 * @return BoBa matrix in 1D TensorFEM ordering.
 */
template<typename functionlike_A_t>
::boba::Matrix<space, double> L_matrix_1d(
   mfem::FiniteElementSpace& fes,
   const functionlike_A_t& function_A,
   size_t feOrder,
   size_t Nx,
   std::optional<mfem::AssemblyLevel> assembly_level = std::nullopt)
{
   // convert a function call like "y = f(x)"  into "f(x, y)"
   auto lambda_func = [=](const mfem::Vector &x, mfem::Vector &y)
   {
      y(0) = function_A(x(0));
   };

   mfem::VectorFunctionCoefficient vfc(1, lambda_func);

   // Get mfem matrix
   auto L_matrix_mfem_ordering = sparse_matrix_to_boba_matrix(L_matrix_core(fes, vfc, assembly_level));
   auto basis_size = feOrder + 1_z;

   // reshape to matrix
   ::boba::Matrix<space, double> L_matrix_full_ordering({basis_size*Nx, basis_size*Nx});

   L_matrix_full_ordering.reshape(L_matrix_mfem_ordering);

   return L_matrix_full_ordering;
}

/**
 * @brief Assemble a 2D first derivative operator sparse matrix in MFEM ordering.
 *
 * The velocity field is `A(x, y)` in the x direction and `B(x, y)` in the y
 * direction, corresponding to
 * `A(x, y) * partial / partial_x + B(x, y) * partial / partial_y`. This
 * function extracts the corresponding full matrix in MFEM degree-of-freedom
 * ordering. Reading `L_matrix_1d` first may make this function easier to parse.
 *
 * @param fes Finite element space for the operator.
 * @param function_2d_A Callable evaluated as the x velocity component.
 * @param function_2d_B Callable evaluated as the y velocity component.
 * @param assembly_level Optional MFEM assembly level; defaults to FULL in 2D.
 * @return MFEM sparse matrix using MFEM degree-of-freedom ordering.
 */
template<typename functionlike_A_t, typename functionlike_B_t>
mfem::SparseMatrix L_matrix_2d_mfem(
   mfem::FiniteElementSpace& fes,
   const functionlike_A_t& function_2d_A,
   const functionlike_B_t& function_2d_B,
   std::optional<mfem::AssemblyLevel> assembly_level = std::nullopt)
{
   checkpoint();
   auto lambda_func = [=](const mfem::Vector &x, mfem::Vector &y)
   {
      y(0) = function_2d_A(x(0), x(1));
      y(1) = function_2d_B(x(0), x(1));
   };

   checkpoint();
   mfem::VectorFunctionCoefficient vfc(2, lambda_func);

   // Get mfem matrix
   checkpoint();
   return L_matrix_core(fes, vfc, assembly_level);
}

/**
 * @brief Assemble a 2D first derivative matrix in TensorFEM ordering.
 *
 * This wraps `L_matrix_2d_mfem`, copies the MFEM matrix to BoBa, and permutes it
 * with `mfem_ordering_to_tensorfem_ordering`.
 *
 * @param assembly_level Optional MFEM assembly level; defaults to FULL in 2D.
 *
 * @see L_matrix_2d_mfem
 * @see mfem_ordering_to_tensorfem_ordering
 */
template<typename functionlike_A_t, typename functionlike_B_t>
::boba::Matrix<space, double> L_matrix_2d(
   mfem::FiniteElementSpace& fes,
   const functionlike_A_t& function_2d_A,
   const functionlike_B_t& function_2d_B,
   size_t feOrder, size_t Nx, size_t Ny,
   std::optional<mfem::AssemblyLevel> assembly_level = std::nullopt)
{
   // Get mfem matrix
   auto L_matrix_mfem_ordering = sparse_matrix_to_boba_matrix(L_matrix_2d_mfem(
      fes, function_2d_A, function_2d_B, assembly_level));
   auto basis_size = feOrder + 1_z;

   return mfem_ordering_to_tensorfem_ordering(L_matrix_mfem_ordering, Nx, basis_size, Ny);
}

/**
 * @brief Assemble the upwind DG spatial matrix for M u' = K u + f.
 *
 * This follows MFEM's nonconservative advection example. It differs from the
 * transpose and DGTrace formulation in L_matrix_core, so the two assembly
 * paths must not be interchanged. The result is in MFEM ordering and has not
 * been mass inverted. The velocity coefficient is used during assembly.
 */
template<typename velocity_coeff_t>
mfem::SparseMatrix assemble_nonconservative_dg_advection_matrix(
   mfem::FiniteElementSpace& fes, velocity_coeff_t& velocity)
{
   mfem::BilinearForm advection_form(&fes);
   advection_form.AddDomainIntegrator(
      new mfem::ConvectionIntegrator(velocity, -1.0));
   advection_form.AddInteriorFaceIntegrator(
      new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
   advection_form.AddBdrFaceIntegrator(
      new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
   // Preserve the DG face entries used by the reference MFEM advection example.
   advection_form.Assemble(0);
   advection_form.Finalize(0);
   return advection_form.SpMat();
}

/**
 * @brief Build the mass-inverted 1D upwind DG advection operator.
 *
 * The velocity is constant, and the mesh spans [0, domain_length]. The
 * returned host matrix is M^{-1}K in the finite element space's 1D ordering.
 * The basis is an MFEM BasisType value for the DG nodal basis.
 */
inline boba::Matrix<boba::host_space, double> make_1d_dg_advection_operator(
   size_t elements, int order, int basis, double speed,
   double domain_length = 1.0)
{
   boba_always_assert(elements > 0 && std::isfinite(domain_length) &&
                      domain_length > 0.0, "The 1D advection mesh must be positive.");
   auto mesh = make_mesh_1d(elements, domain_length);
   mfem::DG_FECollection fec(order, 1, basis);
   mfem::FiniteElementSpace fes(&mesh, &fec);
   mfem::VectorFunctionCoefficient velocity(1,
      [speed](const mfem::Vector&, mfem::Vector& value) { value(0) = speed; });
   auto advection_matrix =
      assemble_nonconservative_dg_advection_matrix(fes, velocity);

   mfem::ConstantCoefficient one(1.0);
   auto mass = Mass_matrix_core(fes, one);
   const size_t size = static_cast<size_t>(fes.GetVSize());
   boba::Matrix<boba::host_space, double> operator_matrix({size, size});
   auto operator_view = operator_matrix.view();
   std::unique_ptr<mfem::DenseMatrix> dense(advection_matrix.ToDenseMatrix());
   for (size_t row = 0; row < size; ++row)
   {
      for (size_t col = 0; col < size; ++col)
      {
         operator_view({row, col}) = (*dense)(static_cast<int>(row),
                                               static_cast<int>(col));
      }
   }
   mfem::Vector zero(fes.GetVSize());
   zero = 0.0;
   apply_inverse_dg_mass_blocks(fes, mass, operator_matrix, zero);
   return operator_matrix;
}

/**
 * @brief Build A_x tensor I + I tensor A_y through BoBa's Kronecker sum.
 *
 * The factors have the same square shape. Entry filtering is explicit and
 * defaults to keeping all entries, preserving the existing TT constructor.
 */
template<boba::execution_space Space>
boba::TensorTrainMatrix<2, Space, double> make_separable_advection_tt_operator(
   const boba::Matrix<boba::host_space, double>& x,
   const boba::Matrix<boba::host_space, double>& y,
   double entry_tolerance = 0.0,
   double relative_tolerance = 1.0e-12, double absolute_tolerance = 1.0e-12)
{
   boba_always_assert_equal(x.sizes(), y.sizes(), "1D operator sizes differ.");
   boba_always_assert_equal(x.rows(), x.cols(), "1D operators must be square.");
   boba_always_assert(std::isfinite(entry_tolerance) && entry_tolerance >= 0.0,
                      "Entry filtering tolerance must be finite and nonnegative.");
   boba::Array<boba::Matrix<Space, double>, 2> factors{x, y};
   if (entry_tolerance > 0.0)
   {
      for (auto& factor : factors)
      {
         auto values = factor.view();
         boba::loop<Space, 1>(factor.size(),
            [=] __boba_host_device__(size_t i)
            {
               if (boba::abs(values(i)) <= entry_tolerance) { values(i) = 0.0; }
            });
      }
   }
   return boba::make_ttm_kronecker_sum(factors, relative_tolerance, absolute_tolerance);
}

/**
 * @brief Apply separable advection without a dense 2D matrix.
 *
 * Mode zero is the fastest varying coordinate. The full-vector cutoff of
 * 1e-14 is retained. CPU application keeps the sparse row loop; device spaces
 * use BoBa's TTM application without host copies or SVD truncation.
 * TTMVEC_METHOD selects standard or low-memory device sum factorization.
 */
template<boba::execution_space Space>
struct SeparableAdvectionOperator2D
{
   using Row = std::vector<std::pair<size_t, double>>;
   using Vector = boba::Vector<Space, double>;
   size_t mode_size;
   std::vector<Row> x_rows, y_rows;
   boba::TensorTrainMatrix<2, Space, double> matrix;

   SeparableAdvectionOperator2D(
      const boba::Matrix<boba::host_space, double>& x,
      const boba::Matrix<boba::host_space, double>& y)
      : mode_size(x.rows())
   {
      if constexpr (Space == boba::host_space)
      {
         boba_always_assert_equal(x.sizes(), y.sizes(), "1D operator sizes differ.");
         boba_always_assert_equal(x.rows(), x.cols(), "1D operators must be square.");
         x_rows.resize(mode_size);
         y_rows.resize(mode_size);
         auto x_view = x.const_view();
         auto y_view = y.const_view();
         for (size_t row = 0; row < mode_size; ++row)
         {
            for (size_t col = 0; col < mode_size; ++col)
            {
               const double x_value = x_view({row, col});
               const double y_value = y_view({row, col});
               if (std::abs(x_value) > 1.0e-14) { x_rows[row].emplace_back(col, x_value); }
               if (std::abs(y_value) > 1.0e-14) { y_rows[row].emplace_back(col, y_value); }
            }
         }
      }
      else
      {
         matrix = make_separable_advection_tt_operator<Space>(x, y, 1.0e-14, 0.0, 0.0);
      }
   }

   Vector operator*(const Vector& state) const
   {
      if constexpr (Space == boba::host_space)
      {
         boba_always_assert_equal(state.size(), mode_size * mode_size,
                                  "Full state size differs from the operator.");
         Vector result({mode_size * mode_size});
         auto input = state.const_view();
         auto output = result.view();
         for (size_t y = 0; y < mode_size; ++y)
         {
            for (size_t x = 0; x < mode_size; ++x)
            {
               double value = 0.0;
               for (const auto& [col, coefficient] : x_rows[x])
               {
                  value += coefficient * input(col + mode_size * y);
               }
               for (const auto& [col, coefficient] : y_rows[y])
               {
                  value += coefficient * input(x + mode_size * col);
               }
               output(x + mode_size * y) = value;
            }
         }
         return result;
      }
      else
      {
         return matrix * state;
      }
   }
};

} // namespace tensor_fem
