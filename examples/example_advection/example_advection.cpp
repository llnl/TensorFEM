// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection.cpp
 * @brief Explicit and implicit tensor train advection with prescribed inflow.
 *
 * On Omega = (0,1)^2, solve
 *
 *   u_t + a u_x + b u_y = 0,  a = cos(theta),  b = sin(theta),
 *   u(x,y,0) = 0.
 *
 * Each side of the square is assigned the same bump in its transverse
 * coordinate, multiplied by a time pulse: u(x,0,t) = u(x,1,t) = g(x) p(t)
 * and u(0,y,t) = u(1,y,t) = g(y) p(t), where r = 0.3 and
 *
 *   g(s) = exp(1/r^2 - 1/(r^2 - (s - 0.5)^2))  if |s - 0.5| < r,
 *          0                                  otherwise.
 *
 * For pulse duration D (default 0.25), the smooth time envelope is
 *
 *   p(t) = exp(4 - 1/((t/D)(1-t/D)))  if 0 < t < D,
 *          0                         otherwise.
 *
 * Thus the initially zero boundary rises to one at t=D/2, falls, and
 * returns to zero at t=D. Only the inflow portions of the boundary enter
 * the numerical solution.
 *
 * The upwind DG flux uses prescribed data only where (a,b) dot n < 0;
 * outflow is determined by the interior solution. MFEM assembles the DG
 * advection, mass, and boundary operators. On this Cartesian mesh the
 * mass-inverted operator is assembled from two 1D factors, avoiding a dense
 * 2D matrix. BoBa carries out SSP RK3 steps with either a full vector or a
 * tensor train. The implicit tensor train solve uses AMEn with L-stable
 * SDIRK2 time stepping by default; midpoint and backward Euler remain
 * selectable. Enabled schemes are compared at the end.
 * Backward characteristics give an exact solution: the value is zero until a
 * characteristic reaches an inflow side, then equals the spatial bump
 * times the pulse at the time that characteristic entered the domain.
 * The default Gauss-Legendre basis may be changed to Gauss-Lobatto to
 * exercise the general element-block mass inverse.
 *
 * Run:
 *     make example_advection && ./example_advection_cpu.out --theta 0.7853981633974483
 * With no scheme flags, all three schemes run and are compared. Pass scheme
 * flags to select a subset.
 * To display the evolving solutions, start GLVis with `glvis` on the same host, then add
 * `--visualize` to the example command:
 *     make example_advection && ./example_advection_cpu.out --theta 0.7853981633974483 --visualize
 * To check convergence at T=0.1, run
 * `python3 examples/example_advection/run_convergence.py`.
 */

#include "advection_explicit.hpp"
#include "advection_implicit.hpp"
#include "advection_input.hpp"
#include "advection_operators.hpp"
#include "advection_verification.hpp"
#include "../../include/tensorfem/glvis_time_series.hpp"

#include <chrono>
#include <cmath>

using advection_example::Parameters;
using advection_example::Train;
using advection_example::TrainMatrix;
using advection_example::FullVector;
using advection_example::FullMatrix;
using SeparableFullOperator =
  tensor_fem::SeparableAdvectionOperator2D<advection_example::space>;
using advection_example::bump;
using advection_example::time_pulse;
using advection_example::relative_tolerance;
using advection_example::absolute_tolerance;
using tensor_fem::apply_inverse_dg_mass_to_vector;
using tensor_fem::make_1d_dg_advection_operator;

int main(int argc, char* argv[])
{
  boba::init();

  //
  // Inputs
  //
  const Parameters input = advection_example::parse_parameters(argc, argv);

  //
  // Derived parameters
  //
  const double a = std::cos(input.theta);
  const double b = std::sin(input.theta);
  const size_t n = input.resolution;
  const size_t mode_size = n * (input.order + 1);
  auto mesh = tensor_fem::make_cartesian_mesh_2d(n, n, 1.0, 1.0);
  mfem::DG_FECollection fec(input.order, 2,
    input.gauss_lobatto ? mfem::BasisType::GaussLobatto :
                          mfem::BasisType::GaussLegendre);
  mfem::FiniteElementSpace fes(&mesh, &fec);

  // On a horizontal side g(y)=0; on a vertical side g(x)=0.
  auto boundary_data = [](double x, double y) { return bump(x) + bump(y); };

  //
  // Construct operators
  //
  mfem::VectorFunctionCoefficient velocity(2,
    [a, b](const mfem::Vector&, mfem::Vector& value)
    {
      value(0) = a;
      value(1) = b;
    });
  // Match MFEM's advection example: M du/dt = K u + boundary_rhs.
  auto advection_matrix =
    tensor_fem::assemble_nonconservative_dg_advection_matrix(fes, velocity);
  auto mass_matrix = tensor_fem::Mass_matrix_2d_mfem_sparse(
    fes, [](double, double) { return 1.0; });

  //
  // Generate source
  //
  mfem::FunctionCoefficient inflow_data([&boundary_data](const mfem::Vector& point)
  {
    return boundary_data(point(0), point(1));
  });
  auto source_mfem = tensor_fem::inflow_boundary_vector_core(fes, velocity,
                                                              inflow_data);

  // DG mass matrices have independent element blocks. Invert the mass for the
  // source without forming a dense 2D advection matrix.
  const size_t total_dofs = static_cast<size_t>(fes.GetVSize());
  apply_inverse_dg_mass_to_vector(fes, mass_matrix, source_mfem);
  auto source_mfem_boba = tensor_fem::vector_to_boba_vector(source_mfem);
  auto source_vector = tensor_fem::mfem_ordering_to_tensorfem_ordering(
    source_mfem_boba, n, input.order + 1, n);

  // Constant velocity and a Cartesian product mesh make the mass-inverted
  // spatial operator A_x ⊗ I + I ⊗ A_y. Assemble only its 1D factors.
  const auto basis = input.gauss_lobatto ? mfem::BasisType::GaussLobatto :
                                          mfem::BasisType::GaussLegendre;
  auto host_x = make_1d_dg_advection_operator(n, input.order, basis, a);
  auto host_y = make_1d_dg_advection_operator(n, input.order, basis, b);
  SeparableFullOperator full_operator(host_x, host_y);

  //
  // Form tensor train objects without a dense 2D matrix or its large SVD.
  //
  TrainMatrix spatial_operator;
  Train source;
  double operator_error = 0.0;
  double tt_compression_seconds = 0.0;
  auto pulse = [&](double source_time)
  {
    return time_pulse(source_time, input.pulse_duration);
  };
  if (input.explicit_tt || input.implicit_tt)
  {
    const auto compression_start = std::chrono::steady_clock::now();
    spatial_operator =
      tensor_fem::make_separable_advection_tt_operator<advection_example::space>(
        host_x, host_y);
    source = boba::compress_to_TensorTrain<2>(
      boba::reshape<2>(source_vector, {mode_size, mode_size}),
      relative_tolerance, absolute_tolerance);
    if (input.implicit_tt)
    {
      // The first inflow pulse is tiny; an absolute cutoff can dominate its RHS.
      spatial_operator.svd_tolerance_absolute = 0.0;
      source.svd_tolerance_absolute = 0.0;
    }
    tt_compression_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - compression_start).count();

    // Check both factorized forms against the assembled 2D operator.
    operator_error = advection_example::verify_factorized_operators(
      fes, mass_matrix, advection_matrix, full_operator,
      spatial_operator, source, source_vector,
      n, input.order, input.pulse_duration);
  }

  Train solution({mode_size, mode_size});
  solution.fill_with_zeros();
  FullVector full_solution({total_dofs});
  full_solution.fill_with_zeros();
  Train implicit_solution({mode_size, mode_size});
  implicit_solution.fill_with_zeros();

  // Each enabled scheme owns a GLVis window. Convert states only for frames
  // selected by the requested cadence, since TT decompression is expensive.
  tensor_fem::GLVisTimeSeries tt_visualizer(
    mesh, "Advection explicit TT", input.visualize && input.explicit_tt,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries full_visualizer(
    mesh, "Advection explicit full", input.visualize && input.explicit_full,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries implicit_visualizer(
    mesh, "Advection implicit TT", input.visualize && input.implicit_tt,
    input.visualize_every);
  const auto show_tt = [&](const Train& state, double time,
                           size_t step, bool final)
  {
    if (!tt_visualizer.wants_frame(step, final)) { return; }
    auto values = boba::flatten(state.decompress());
    auto gf = tensor_fem::make_gf_2d(mesh, fes, values, input.order);
    tt_visualizer.show(gf, time, step, final);
  };
  const auto show_full = [&](const FullVector& state, double time,
                             size_t step, bool final)
  {
    if (!full_visualizer.wants_frame(step, final)) { return; }
    auto gf = tensor_fem::make_gf_2d(mesh, fes, state, input.order);
    full_visualizer.show(gf, time, step, final);
  };
  const auto show_implicit = [&](const Train& state, double time,
                                 size_t step, bool final)
  {
    if (!implicit_visualizer.wants_frame(step, final)) { return; }
    auto values = boba::flatten(state.decompress());
    auto gf = tensor_fem::make_gf_2d(mesh, fes, values, input.order);
    implicit_visualizer.show(gf, time, step, final);
  };
  show_tt(solution, 0.0, 0, false);
  show_full(full_solution, 0.0, 0, false);
  show_implicit(implicit_solution, 0.0, 0, false);

  TrainMatrix identity({mode_size, mode_size}, {mode_size, mode_size});
  const tensor_fem::AMEnSolveOptions amen_options{
    .convergence_tolerance = input.amen_tolerance,
    .max_relative_residual = input.max_implicit_residual,
    .initial_sweeps = input.amen_initial_sweeps,
    .max_sweeps = input.amen_max_sweeps,
    .kickrank = input.amen_kickrank,
    .max_direct_solve_size = input.amen_max_direct_solve_size,
  };
  tensor_fem::CheckedAMEnSolver amen_solver(amen_options, 1729);
  if (input.implicit_tt)
  {
    identity.set_to_identity_train();
    identity.svd_tolerance_absolute = 0.0;
    implicit_solution.svd_tolerance_absolute = 0.0;
  }

  //
  // Perform timestepping
  //
  const double speed_sum = std::abs(a) + std::abs(b);
  const double h = 1.0 / static_cast<double>(n);
  const double max_dt = input.cfl * h /
                        ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum);
  const auto explicit_run = advection_example::run_explicit_advection(
    spatial_operator, source, solution,
    full_operator, source_vector, full_solution,
    input.explicit_tt, input.explicit_full,
    input.end_time, max_dt, pulse,
    [&](double time, size_t step, const Train& tt, const FullVector& full)
    {
      const bool final = time >= input.end_time;
      show_tt(tt, time, step, final);
      show_full(full, time, step, final);
    });

  // The implicit method has its own time grid. Stable implicit steps can be
  // larger than the explicit steps without changing either explicit scheme.
  advection_example::ImplicitRunStats implicit_run;
  if (input.implicit_tt)
  {
    const double implicit_max_dt = input.implicit_cfl * h /
      ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum *
       static_cast<double>(input.implicit_substeps));
    const auto method = input.implicit_method == "sdirk2" ?
      tensor_fem::LinearImplicitMethod::sdirk2 :
      input.implicit_method == "midpoint" ?
      tensor_fem::LinearImplicitMethod::midpoint :
      tensor_fem::LinearImplicitMethod::backward_euler;
    implicit_run = advection_example::run_implicit_advection(
      spatial_operator, identity, source, implicit_solution,
      amen_solver, method, input.end_time, implicit_max_dt, pulse,
      [&](double time, size_t step, const Train& state)
      {
        show_implicit(state, time, step, time >= input.end_time);
      });
  }
  const advection_example::VerificationInputs verification{
    .input = input,
    .mesh = mesh,
    .fes = fes,
    .solution = solution,
    .full_solution = full_solution,
    .implicit_solution = implicit_solution,
    .time = explicit_run.final_time,
    .a = a,
    .b = b,
    .operator_error = operator_error,
    .tt_compression_seconds = tt_compression_seconds,
    .explicit_run = explicit_run,
    .implicit_run = implicit_run,
  };
  advection_example::verify_and_report(verification);
  boba::finalize();
  return 0;
}
