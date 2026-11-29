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
 * To display the final solution, start GLVis with `glvis` on the same host, then add
 * `--visualize` to the example command:
 *     make example_advection && ./example_advection_cpu.out --theta 0.7853981633974483 --visualize
 * To check convergence at T=0.1, run
 * `python3 examples/example_advection/run_convergence.py`.
 */

#include "../common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

constexpr boba::execution_space space = boba::default_execution_space;
constexpr double radius = 0.3;
constexpr double relative_tolerance = 1.0e-12;
constexpr double absolute_tolerance = 1.0e-14;

double bump(double s)
{
  const double distance = s - 0.5;
  constexpr double radius_squared = radius * radius;
  if (std::abs(distance) >= radius)
  {
    return 0.0;
  }
  return std::exp(1.0 / radius_squared -
                  1.0 / (radius_squared - distance * distance));
}

double time_pulse(double time, double duration)
{
  if (time <= 0.0 || time >= duration)
  {
    return 0.0;
  }
  const double phase = time / duration;
  return std::exp(4.0 - 1.0 / (phase * (1.0 - phase)));
}

double exact_solution(double x, double y, double time, double a, double b,
                      double pulse_duration)
{
  const double infinity = std::numeric_limits<double>::infinity();
  const double time_to_x_boundary = a > 0.0 ? x / a :
                                    a < 0.0 ? (1.0 - x) / -a : infinity;
  const double time_to_y_boundary = b > 0.0 ? y / b :
                                    b < 0.0 ? (1.0 - y) / -b : infinity;
  const double boundary_time = std::min(time_to_x_boundary, time_to_y_boundary);
  if (boundary_time > time)
  {
    return 0.0;
  }
  const double amplitude = time_pulse(time - boundary_time, pulse_duration);
  return amplitude * (time_to_x_boundary <= time_to_y_boundary ?
                      bump(y - b * boundary_time) :
                      bump(x - a * boundary_time));
}

struct Parameters
{
  size_t resolution = 8;
  size_t order = 1;
  double theta = std::acos(-1.0) / 4.0;
  double end_time = 0.5;
  double pulse_duration = 0.25;
  double cfl = 0.5;
  double implicit_cfl = 1.5;
  double max_l2_error = 0.0;
  double max_implicit_difference = 0.1;
  double amen_tolerance = 1.0e-3;
  double max_implicit_residual = 1.0e-2;
  size_t amen_initial_sweeps = 1;
  size_t amen_max_sweeps = 20;
  size_t amen_kickrank = 2;
  int amen_max_direct_solve_size = 800;
  size_t implicit_substeps = 1;
  std::string implicit_method = "sdirk2";
  bool explicit_tt = false;
  bool explicit_full = false;
  bool implicit_tt = false;
  bool gauss_lobatto = false;
  bool visualize = false;
};

using Train = boba::TensorTrain<2, space, double>;
using TrainMatrix = boba::TensorTrainMatrix<2, space, double>;
using FullVector = boba::Vector<space, double>;
using FullMatrix = boba::Matrix<space, double>;

void apply_inverse_dg_mass_blocks(const mfem::FiniteElementSpace& fes,
                                  const mfem::SparseMatrix& mass,
                                  boba::Matrix<boba::host_space, double>& operator_matrix,
                                  mfem::Vector& source)
{
  const int total_dofs = fes.GetVSize();
  boba_always_assert_equal(operator_matrix.rows(), static_cast<size_t>(total_dofs),
                           "Mass and operator row counts differ.");
  boba_always_assert_equal(operator_matrix.cols(), static_cast<size_t>(total_dofs),
                           "Advection operator must be square.");
  boba_always_assert_equal(source.Size(), total_dofs,
                           "Mass and source sizes differ.");

  auto operator_view = operator_matrix.view();
  std::vector<bool> visited(static_cast<size_t>(total_dofs), false);
  mfem::Array<int> dofs;
  for (int element = 0; element < fes.GetNE(); ++element)
  {
    fes.GetElementDofs(element, dofs);
    const int block_size = dofs.Size();
    mfem::DenseMatrix local_mass(block_size);
    mfem::DenseMatrix local_operator(block_size, total_dofs);
    mfem::Vector local_source(block_size), updated_source(block_size);
    for (int i = 0; i < block_size; ++i)
    {
      const int row = dofs[i];
      boba_always_assert(row >= 0 && row < total_dofs,
                         "DG mass block contains an invalid DOF.");
      boba_always_assert(!visited[static_cast<size_t>(row)],
                         "DG elements must have disjoint DOFs.");
      visited[static_cast<size_t>(row)] = true;
      local_source(i) = source(row);
      for (int j = 0; j < block_size; ++j)
      {
        local_mass(i, j) = mass(row, dofs[j]);
      }
      for (int col = 0; col < total_dofs; ++col)
      {
        local_operator(i, col) = operator_view({static_cast<size_t>(row),
                                                static_cast<size_t>(col)});
      }
    }

    mfem::DenseMatrixInverse inverse_mass(local_mass, true);
    inverse_mass.Mult(local_operator);
    inverse_mass.Mult(local_source, updated_source);
    for (int i = 0; i < block_size; ++i)
    {
      const size_t row = static_cast<size_t>(dofs[i]);
      source(dofs[i]) = updated_source(i);
      for (int col = 0; col < total_dofs; ++col)
      {
        operator_view({row, static_cast<size_t>(col)}) = local_operator(i, col);
      }
    }
  }
  boba_always_assert(std::all_of(visited.begin(), visited.end(),
                                 [](bool value) { return value; }),
                     "Every DG DOF must belong to an element mass block.");
}

void apply_inverse_dg_mass_to_vector(const mfem::FiniteElementSpace& fes,
                                     const mfem::SparseMatrix& mass,
                                     mfem::Vector& values)
{
  boba_always_assert_equal(values.Size(), fes.GetVSize(),
                           "Mass and vector sizes differ.");
  mfem::Array<int> dofs;
  for (int element = 0; element < fes.GetNE(); ++element)
  {
    fes.GetElementDofs(element, dofs);
    mfem::DenseMatrix local_mass(dofs.Size());
    mfem::Vector local_values(dofs.Size()), updated_values(dofs.Size());
    for (int i = 0; i < dofs.Size(); ++i)
    {
      local_values(i) = values(dofs[i]);
      for (int j = 0; j < dofs.Size(); ++j)
      {
        local_mass(i, j) = mass(dofs[i], dofs[j]);
      }
    }
    mfem::DenseMatrixInverse inverse_mass(local_mass, true);
    inverse_mass.Mult(local_values, updated_values);
    for (int i = 0; i < dofs.Size(); ++i)
    {
      values(dofs[i]) = updated_values(i);
    }
  }
}

boba::Matrix<boba::host_space, double> make_1d_advection_operator(
  size_t elements, int order, int basis, double speed)
{
  auto mesh = tensor_fem::make_mesh_1d(elements, 1.0);
  mfem::DG_FECollection fec(order, 1, basis);
  mfem::FiniteElementSpace fes(&mesh, &fec);
  mfem::VectorFunctionCoefficient velocity(1,
    [speed](const mfem::Vector&, mfem::Vector& value) { value(0) = speed; });
  mfem::BilinearForm advection_form(&fes);
  advection_form.AddDomainIntegrator(new mfem::ConvectionIntegrator(velocity, -1.0));
  advection_form.AddInteriorFaceIntegrator(
    new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
  advection_form.AddBdrFaceIntegrator(
    new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
  advection_form.Assemble(0);
  advection_form.Finalize(0);

  mfem::ConstantCoefficient one(1.0);
  auto mass = tensor_fem::Mass_matrix_core(fes, one);
  const size_t size = static_cast<size_t>(fes.GetVSize());
  boba::Matrix<boba::host_space, double> operator_matrix({size, size});
  auto operator_view = operator_matrix.view();
  std::unique_ptr<mfem::DenseMatrix> dense(advection_form.SpMat().ToDenseMatrix());
  for (size_t row = 0; row < size; ++row)
  {
    for (size_t col = 0; col < size; ++col)
    {
      operator_view({row, col}) = (*dense)(static_cast<int>(row), static_cast<int>(col));
    }
  }
  mfem::Vector zero(fes.GetVSize());
  zero = 0.0;
  apply_inverse_dg_mass_blocks(fes, mass, operator_matrix, zero);
  return operator_matrix;
}

struct SeparableFullOperator
{
  using Row = std::vector<std::pair<size_t, double>>;
  size_t mode_size;
  std::vector<Row> x_rows, y_rows;

  SeparableFullOperator(const boba::Matrix<boba::host_space, double>& x,
                        const boba::Matrix<boba::host_space, double>& y)
    : mode_size(x.rows()), x_rows(mode_size), y_rows(mode_size)
  {
    boba_always_assert_equal(x.sizes(), y.sizes(), "1D operator sizes differ.");
    auto x_view = x.const_view();
    auto y_view = y.const_view();
    for (size_t row = 0; row < mode_size; ++row)
    {
      for (size_t col = 0; col < mode_size; ++col)
      {
        const double x_value = x_view({row, col});
        const double y_value = y_view({row, col});
        if (std::abs(x_value) > 1.0e-14)
        {
          x_rows[row].emplace_back(col, x_value);
        }
        if (std::abs(y_value) > 1.0e-14)
        {
          y_rows[row].emplace_back(col, y_value);
        }
      }
    }
  }

  FullVector operator*(const FullVector& state) const
  {
    boba::Vector<boba::host_space, double> host_state(state);
    boba::Vector<boba::host_space, double> host_result({mode_size * mode_size});
    auto input = host_state.const_view();
    auto output = host_result.view();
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
    return FullVector(host_result);
  }
};

template<class Operator, class State>
State right_hand_side(const Operator& spatial_operator,
                      const State& source,
                      const State& state,
                      double time,
                      double pulse_duration)
{
  auto result = spatial_operator * state;
  auto inflow = source;
  inflow *= time_pulse(time, pulse_duration);
  result += inflow;
  if constexpr (std::is_same_v<State, Train>)
  {
    result.round();
  }
  return result;
}

template<class Operator, class State>
void step_ssp_rk3(const Operator& spatial_operator,
                  const State& source,
                  double time,
                  double dt,
                  double pulse_duration,
                  State& state)
{
  auto update = right_hand_side(spatial_operator, source, state,
                                time, pulse_duration);
  update *= dt;
  auto stage_one = state + update;
  if constexpr (std::is_same_v<State, Train>)
  {
    stage_one.round();
  }

  update = right_hand_side(spatial_operator, source, stage_one,
                           time + dt, pulse_duration);
  update *= dt;
  auto stage_two = stage_one + update;
  stage_two *= 0.25;
  auto old_state = state;
  old_state *= 0.75;
  stage_two += old_state;
  if constexpr (std::is_same_v<State, Train>)
  {
    stage_two.round();
  }

  update = right_hand_side(spatial_operator, source, stage_two,
                           time + 0.5 * dt, pulse_duration);
  update *= dt;
  auto next_state = stage_two + update;
  next_state *= 2.0 / 3.0;
  old_state = state;
  old_state *= 1.0 / 3.0;
  next_state += old_state;
  if constexpr (std::is_same_v<State, Train>)
  {
    next_state.round();
  }
  state = std::move(next_state);
}

} // namespace

int main(int argc, char* argv[])
{
  boba::init();

  //
  // Inputs
  //
  Parameters input;
  boba::argparser args(argc, argv);
  args.add_optional_argument(input.resolution, "-n", "--resolution", "Elements in each direction.");
  args.add_optional_argument(input.order, "-p", "--order", "DG polynomial order.");
  args.add_optional_argument(input.theta, "-t", "--theta", "Advection angle in radians.");
  args.add_optional_argument(input.end_time, "-T", "--end_time", "Final time.");
  args.add_optional_argument(input.pulse_duration, "-D", "--pulse_duration",
                             "Duration of the smooth inflow pulse.");
  args.add_optional_argument(input.cfl, "-C", "--cfl", "CFL scaling in (0, 1].");
  args.add_optional_argument(input.implicit_cfl, "-IC", "--implicit_cfl",
                             "Implicit CFL scaling (positive; default 1.5).");
  args.add_optional_argument(input.max_l2_error, "-E", "--max_l2_error",
                             "Absolute L2 error limit for verification; 0 disables it.");
  args.add_optional_argument(input.explicit_tt, "-et", "--explicit_tt",
                             "Run explicit SSP RK3 with tensor trains.");
  args.add_optional_argument(input.explicit_full, "-ef", "--explicit_full",
                             "Run explicit SSP RK3 with a full vector and separable operator.");
  args.add_optional_argument(input.implicit_tt, "-it", "--implicit_tt",
                             "Run an implicit tensor train AMEn scheme.");
  args.add_optional_argument(input.implicit_method, "-im", "--implicit_method",
                             "Implicit scheme: sdirk2 (default), midpoint, or backward_euler.");
  args.add_optional_argument(input.implicit_substeps, "-is", "--implicit_substeps",
                             "Divide the implicit CFL step by this factor (default: 1).");
  args.add_optional_argument(input.max_implicit_difference, "-ID", "--max_implicit_difference",
                             "Maximum final infinity-norm difference between implicit and explicit schemes.");
  args.add_optional_argument(input.amen_tolerance, "-at", "--amen_tolerance",
                             "Relative residual tolerance for AMEn.");
  args.add_optional_argument(input.max_implicit_residual, "-ir", "--max_implicit_residual",
                             "Maximum relative residual accepted for an implicit stage.");
  args.add_optional_argument(input.amen_max_sweeps, "-as", "--amen_max_sweeps",
                             "Maximum AMEn sweeps if a stage needs retries.");
  args.add_optional_argument(input.amen_initial_sweeps, "-ais",
                             "--amen_initial_sweeps",
                             "AMEn sweeps on the first attempt (default 1).");
  args.add_optional_argument(input.amen_kickrank, "-ak", "--amen_kickrank",
                             "AMEn residual enrichment rank.");
  args.add_optional_argument(input.amen_max_direct_solve_size, "-ads",
                             "--amen_max_direct_solve_size",
                             "Largest local system solved densely by AMEn (default 800).");
  args.add_optional_argument(input.gauss_lobatto, "-L", "--gauss_lobatto",
                             "Use Gauss-Lobatto DG nodes (full element mass blocks).");
  args.add_optional_argument(input.visualize, "-v", "--visualize",
                             "Show the final solution in GLVis on localhost:19916.");
  args.parse_check();

  // Without scheme flags, run and compare all three schemes.
  if (!input.explicit_tt && !input.explicit_full && !input.implicit_tt)
  {
    input.explicit_tt = true;
    input.explicit_full = true;
    input.implicit_tt = true;
  }

  boba_always_assert(input.resolution > 0, "Resolution must be positive.");
  boba_always_assert(input.order <= 4, "This example supports orders 0 through 4.");
  boba_always_assert(std::isfinite(input.theta), "Theta must be finite.");
  boba_always_assert(std::isfinite(input.end_time) && input.end_time > 0.0,
                     "End time must be finite and positive.");
  boba_always_assert(std::isfinite(input.pulse_duration) && input.pulse_duration > 0.0,
                     "Pulse duration must be finite and positive.");
  boba_always_assert(std::isfinite(input.cfl) && input.cfl > 0.0 && input.cfl <= 1.0,
                     "CFL must lie in (0, 1].");
  boba_always_assert(std::isfinite(input.implicit_cfl) && input.implicit_cfl > 0.0,
                     "Implicit CFL must be finite and positive.");
  boba_always_assert(std::isfinite(input.max_l2_error) && input.max_l2_error >= 0.0,
                     "The L2 error limit must be finite and nonnegative.");
  boba_always_assert(std::isfinite(input.max_implicit_difference) &&
                     input.max_implicit_difference >= 0.0,
                     "The implicit comparison limit must be finite and nonnegative.");
  boba_always_assert(std::isfinite(input.amen_tolerance) && input.amen_tolerance > 0.0,
                     "AMEn tolerance must be finite and positive.");
  boba_always_assert(std::isfinite(input.max_implicit_residual) &&
                     input.max_implicit_residual > 0.0,
                     "The implicit residual limit must be finite and positive.");
  boba_always_assert(input.amen_max_sweeps > 0 && input.amen_kickrank > 0,
                     "AMEn sweeps and kickrank must be positive.");
  boba_always_assert(input.amen_initial_sweeps > 0 &&
                     input.amen_initial_sweeps <= input.amen_max_sweeps,
                     "Initial AMEn sweeps must be between 1 and the maximum.");
  boba_always_assert(input.amen_max_direct_solve_size > 0,
                     "AMEn dense local solve threshold must be positive.");
  boba_always_assert(input.implicit_method == "sdirk2" ||
                     input.implicit_method == "midpoint" ||
                     input.implicit_method == "backward_euler",
                     "Implicit method must be sdirk2, midpoint, or backward_euler.");
  boba_always_assert(input.implicit_substeps > 0, "Implicit substeps must be positive.");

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
  mfem::BilinearForm advection_form(&fes);
  // Match MFEM's advection example: M du/dt = K u + boundary_rhs.
  // Assemble(0) retains the face entries needed by the DG flux.
  advection_form.AddDomainIntegrator(
    new mfem::ConvectionIntegrator(velocity, -1.0));
  advection_form.AddInteriorFaceIntegrator(
    new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
  advection_form.AddBdrFaceIntegrator(
    new mfem::NonconservativeDGTraceIntegrator(velocity, -1.0));
  advection_form.Assemble(0);
  advection_form.Finalize(0);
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
  auto host_x = make_1d_advection_operator(n, input.order, basis, a);
  auto host_y = make_1d_advection_operator(n, input.order, basis, b);
  SeparableFullOperator full_operator(host_x, host_y);

  //
  // Form tensor train objects without a dense 2D matrix or its large SVD.
  //
  TrainMatrix spatial_operator;
  Train source;
  double operator_error = 0.0;
  double tt_compression_seconds = 0.0;
  double tt_runtime_seconds = 0.0;
  double full_runtime_seconds = 0.0;
  double implicit_runtime_seconds = 0.0;
  double max_implicit_residual = 0.0;
  if (input.explicit_tt || input.implicit_tt)
  {
    const auto compression_start = std::chrono::steady_clock::now();
    FullMatrix one_d_x = host_x;
    FullMatrix one_d_y = host_y;
    FullMatrix one_d_identity({mode_size, mode_size});
    one_d_identity.set_to_identity_matrix();
    boba::Array<FullMatrix, 2> x_factors{one_d_x, one_d_identity};
    boba::Array<FullMatrix, 2> y_factors{one_d_identity, one_d_y};
    spatial_operator = boba::make_ttm_from_matrices(x_factors) +
                       boba::make_ttm_from_matrices(y_factors);
    spatial_operator.round();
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

  //
  // Verify both factorized operators against MFEM's sparse 2D assembly.
  //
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
      probe_copy, n, input.order + 1, n);
    boba::Vector<boba::host_space, double> host_probe_mfem(probe_mfem_boba);
    mfem::Vector probe_mfem(static_cast<int>(total_dofs));
    auto probe_mfem_view = host_probe_mfem.const_view();
    for (size_t i = 0; i < total_dofs; ++i)
    {
      probe_mfem(static_cast<int>(i)) = probe_mfem_view(i);
    }
    mfem::Vector mfem_update(static_cast<int>(total_dofs));
    advection_form.SpMat().Mult(probe_mfem, mfem_update);
    apply_inverse_dg_mass_to_vector(fes, mass_matrix, mfem_update);
    auto mfem_update_boba = tensor_fem::vector_to_boba_vector(mfem_update);
    auto reference_update = tensor_fem::mfem_ordering_to_tensorfem_ordering(
      mfem_update_boba, n, input.order + 1, n);
    reference_update += source_vector;
    boba_always_assert(boba::norm_difference_inf(full_update, reference_update) < 1.0e-8,
                       "Separable full operator differs from MFEM assembly.");
    auto probe_train = boba::compress_to_TensorTrain<2>(
      boba::reshape<2>(probe, {mode_size, mode_size}),
      relative_tolerance, absolute_tolerance);
    auto compressed_update = right_hand_side(spatial_operator, source, probe_train,
                                             0.5 * input.pulse_duration,
                                             input.pulse_duration);
    operator_error = boba::norm_difference_inf(
      reference_update, boba::flatten(compressed_update.decompress()));
    boba_always_assert(operator_error < 1.0e-8,
                       "Tensor train update differs from the assembled MFEM update.");
  }

  Train solution({mode_size, mode_size});
  solution.fill_with_zeros();
  FullVector full_solution({total_dofs});
  full_solution.fill_with_zeros();
  Train implicit_solution({mode_size, mode_size});
  implicit_solution.fill_with_zeros();

  TrainMatrix identity({mode_size, mode_size}, {mode_size, mode_size});
  boba::TensorTrainAMEN<double> amen_solver;
  boba::random::RandomContext amen_random(1729);
  if (input.implicit_tt)
  {
    identity.set_to_identity_train();
    identity.svd_tolerance_absolute = 0.0;
    implicit_solution.svd_tolerance_absolute = 0.0;
    amen_solver.convergence_tolerance = input.amen_tolerance;
    amen_solver.max_sweeps = input.amen_max_sweeps;
    amen_solver.kickrank = input.amen_kickrank;
    amen_solver.max_direct_solve_size = input.amen_max_direct_solve_size;
  }

  //
  // Perform timestepping
  //
  const double speed_sum = std::abs(a) + std::abs(b);
  const double h = 1.0 / static_cast<double>(n);
  const double max_dt = input.cfl * h /
                        ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum);
  double time = 0.0;
  size_t steps = 0;
  double explicit_difference = 0.0;
  double max_explicit_difference = 0.0;

  while (time < input.end_time)
  {
    const double remaining = input.end_time - time;
    const double dt = std::min(max_dt, remaining);
    if (input.explicit_tt)
    {
      const auto step_start = std::chrono::steady_clock::now();
      step_ssp_rk3(spatial_operator, source, time, dt,
                   input.pulse_duration, solution);
      tt_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
    }
    if (input.explicit_full)
    {
      const auto step_start = std::chrono::steady_clock::now();
      step_ssp_rk3(full_operator, source_vector, time, dt,
                   input.pulse_duration, full_solution);
      full_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
    }
    if (input.explicit_tt && input.explicit_full)
    {
      explicit_difference = boba::norm_difference_inf(
        boba::flatten(solution.decompress()), full_solution);
      max_explicit_difference = std::max(max_explicit_difference, explicit_difference);
      boba_always_assert_le(explicit_difference,
                            1.0e-8 * (1.0 + boba::norm_inf(full_solution)),
                            "Tensor train and full solutions differ at a time step.");
    }
    time = (remaining <= max_dt) ? input.end_time : time + dt;
    ++steps;
  }

  // The implicit method has its own time grid. Stable implicit steps can be
  // larger than the explicit steps without changing either explicit scheme.
  size_t implicit_steps = 0;
  size_t amen_solve_attempts = 0;
  size_t amen_retried_steps = 0;
  if (input.implicit_tt)
  {
    double implicit_time = 0.0;
    const double implicit_max_dt = input.implicit_cfl * h /
      ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum *
       static_cast<double>(input.implicit_substeps));
    boba_always_assert(std::isfinite(implicit_max_dt) && implicit_max_dt > 0.0,
                       "The implicit time step must be finite and positive.");
    const bool midpoint = input.implicit_method == "midpoint";
    const bool sdirk2 = input.implicit_method == "sdirk2";
    const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
    while (implicit_time < input.end_time)
    {
      const double remaining = input.end_time - implicit_time;
      const double dt = std::min(implicit_max_dt, remaining);
      const auto step_start = std::chrono::steady_clock::now();
      const double operator_dt = sdirk2 ? gamma * dt :
                                 midpoint ? 0.5 * dt : dt;
      auto lhs = identity - operator_dt * spatial_operator;
      lhs.svd_tolerance_absolute = 0.0;
      lhs.round();
      bool step_retried = false;
      auto solve_stage = [&](Train rhs, const Train* initial_guess,
                             double stage_time) -> Train
      {
        rhs.svd_tolerance_absolute = 0.0;
        rhs.round();
        const Train& guess = initial_guess == nullptr ? rhs : *initial_guess;
        const double rhs_norm = boba::norm_frobenius(rhs);
        const auto stage_random = amen_random;
        size_t trial_sweeps = input.amen_initial_sweeps;
        bool retried = false;
        for (;;)
        {
          amen_solver.max_sweeps = trial_sweeps;
          auto trial_random = stage_random;
          auto next_solution = amen_solver.solve(lhs, rhs, guess, trial_random);
          ++amen_solve_attempts;
          next_solution.svd_tolerance_absolute = 0.0;
          next_solution.round();
          const double residual = boba::norm_difference_frobenius(
            boba::flatten((lhs * next_solution).decompress()),
            boba::flatten(rhs.decompress())) /
                                  std::max(rhs_norm, 1.0e-14);
          if (std::isfinite(residual) && residual <= input.max_implicit_residual)
          {
            max_implicit_residual = std::max(max_implicit_residual, residual);
            amen_random = std::move(trial_random);
            step_retried = step_retried || retried;
            return next_solution;
          }
          if (trial_sweeps == input.amen_max_sweeps)
          {
            std::cerr << "AMEn residual=" << residual << " rhs_norm=" << rhs_norm
                      << " time=" << stage_time << " dt=" << dt
                      << " sweeps=" << trial_sweeps << '\n';
            boba_always_assert(std::isfinite(residual) &&
                               residual <= input.max_implicit_residual,
                               "AMEn failed the implicit stage residual check.");
          }
          retried = true;
          trial_sweeps += std::min(trial_sweeps,
                                   input.amen_max_sweeps - trial_sweeps);
        }
      };
      const Train* first_guess = implicit_steps == 0 ? nullptr : &implicit_solution;
      if (sdirk2)
      {
        // Stiffly accurate, L-stable two-stage SDIRK:
        // A = [[gamma, 0], [1-gamma, gamma]], b = [1-gamma, gamma].
        auto rhs_one = implicit_solution;
        auto inflow_one = source;
        inflow_one *= gamma * dt *
          time_pulse(implicit_time + gamma * dt, input.pulse_duration);
        rhs_one += inflow_one;
        auto stage_one = solve_stage(std::move(rhs_one), first_guess,
                                     implicit_time + gamma * dt);

        auto stage_update = right_hand_side(
          spatial_operator, source, stage_one, implicit_time + gamma * dt,
          input.pulse_duration);
        stage_update *= (1.0 - gamma) * dt;
        auto rhs_two = implicit_solution + stage_update;
        auto inflow_two = source;
        inflow_two *= gamma * dt *
          time_pulse(implicit_time + dt, input.pulse_duration);
        rhs_two += inflow_two;
        implicit_solution = solve_stage(std::move(rhs_two), &stage_one,
                                        implicit_time + dt);
      }
      else
      {
        auto rhs = implicit_solution;
        if (midpoint)
        {
          // One-stage Gauss implicit Runge-Kutta (implicit midpoint).
          auto transport = spatial_operator * implicit_solution;
          transport *= operator_dt;
          rhs += transport;
        }
        auto inflow = source;
        const double pulse_time = implicit_time + (midpoint ? 0.5 : 1.0) * dt;
        inflow *= dt * time_pulse(pulse_time, input.pulse_duration);
        rhs += inflow;
        implicit_solution = solve_stage(std::move(rhs), first_guess, pulse_time);
      }
      if (step_retried) { ++amen_retried_steps; }
      implicit_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
      implicit_time = (remaining <= implicit_max_dt) ?
        input.end_time : implicit_time + dt;
      ++implicit_steps;
    }
  }

  //
  // Verification
  //
  FullVector explicit_tt_vector({total_dofs});
  FullVector implicit_tt_vector({total_dofs});
  if (input.explicit_tt)
  {
    explicit_tt_vector = boba::flatten(solution.decompress());
  }
  if (input.implicit_tt)
  {
    implicit_tt_vector = boba::flatten(implicit_solution.decompress());
  }
  const FullVector& final_vector = input.explicit_tt ? explicit_tt_vector :
                                   input.explicit_full ? full_solution : implicit_tt_vector;
  auto grid_function = tensor_fem::make_gf_2d(mesh, fes, final_vector, input.order);
  mfem::FunctionCoefficient exact_coefficient([=](const mfem::Vector& point)
  {
    return exact_solution(point(0), point(1), time, a, b,
                          input.pulse_duration);
  });
  const mfem::IntegrationRule* integration_rules[mfem::Geometry::NumGeom] = {};
  integration_rules[mfem::Geometry::SQUARE] =
    &mfem::IntRules.Get(mfem::Geometry::SQUARE, 40);

  const double l2_error = grid_function.ComputeL2Error(exact_coefficient, integration_rules);
  double full_l2_error = 0.0;
  double implicit_l2_error = 0.0;
  if (input.explicit_full)
  {
    auto full_grid_function = tensor_fem::make_gf_2d(
      mesh, fes, full_solution, input.order);
    full_l2_error = full_grid_function.ComputeL2Error(
      exact_coefficient, integration_rules);
  }
  if (input.implicit_tt)
  {
    auto implicit_grid_function = tensor_fem::make_gf_2d(
      mesh, fes, implicit_tt_vector, input.order);
    implicit_l2_error = implicit_grid_function.ComputeL2Error(
      exact_coefficient, integration_rules);
  }
  const double exact_l2_norm = mfem::ComputeLpNorm(2.0, exact_coefficient, mesh,
                                                   integration_rules);
  const double relative_l2_error = exact_l2_norm > 0.0 ?
                                   l2_error / exact_l2_norm :
                                   std::numeric_limits<double>::quiet_NaN();

  boba_always_assert(std::isfinite(l2_error) && std::isfinite(exact_l2_norm),
                     "The exact-solution error and norm must be finite.");
  if (input.explicit_full)
  {
    boba_always_assert(std::isfinite(full_l2_error),
                       "The full-solution L2 error must be finite.");
  }
  if (input.implicit_tt)
  {
    boba_always_assert(std::isfinite(implicit_l2_error),
                       "The implicit-solution L2 error must be finite.");
  }
  if (input.max_l2_error > 0.0)
  {
    boba_always_assert(l2_error <= input.max_l2_error,
                       "L2 error exceeds the requested verification limit.");
    if (input.explicit_full)
    {
      boba_always_assert(full_l2_error <= input.max_l2_error,
                         "Full-solution L2 error exceeds the requested limit.");
    }
    if (input.implicit_tt)
    {
      boba_always_assert(implicit_l2_error <= input.max_l2_error,
                         "Implicit-solution L2 error exceeds the requested limit.");
    }
  }
  double explicit_tt_implicit_difference = 0.0;
  double explicit_full_implicit_difference = 0.0;
  if (input.explicit_tt && input.implicit_tt)
  {
    explicit_tt_implicit_difference = boba::norm_difference_inf(
      explicit_tt_vector, implicit_tt_vector);
    boba_always_assert(std::isfinite(explicit_tt_implicit_difference) &&
                       explicit_tt_implicit_difference <= input.max_implicit_difference,
                       "Explicit TT and implicit TT solutions differ beyond the requested limit.");
  }
  if (input.explicit_full && input.implicit_tt)
  {
    explicit_full_implicit_difference = boba::norm_difference_inf(
      full_solution, implicit_tt_vector);
    boba_always_assert(std::isfinite(explicit_full_implicit_difference) &&
                       explicit_full_implicit_difference <= input.max_implicit_difference,
                       "Explicit full and implicit TT solutions differ beyond the requested limit.");
  }
  if constexpr (not tensor_fem::is_tensorfem_ci())
  {
    std::ofstream mesh_file("example_advection.mesh");
    boba_always_assert(mesh_file.good(), "Cannot open example_advection.mesh.");
    mesh.Print(mesh_file);
    grid_function.Save("example_advection.gf");
  }

  const double final_norm = boba::norm_frobenius(final_vector);
  boba_always_assert(std::isfinite(final_norm),
                     "Expected a finite solution driven by inflow.");
  if (input.visualize)
  {
    if constexpr (tensor_fem::is_tensorfem_ci())
    {
      std::cerr << "GLVis visualization is disabled in this CI build.\n";
    }
    else
    {
      mfem::socketstream visualization_socket;
      visualization_socket.open("localhost", 19916);
      if (visualization_socket.good())
      {
        tensor_fem::glvis_visualize(mesh, grid_function, visualization_socket,
                                   "Advection final solution");
      }
      else
      {
        std::cerr << "Could not connect to GLVis on localhost:19916. Start"
                  << " `glvis` on this host before using --visualize. The solution"
                  << " was saved to example_advection.mesh and"
                  << " example_advection.gf.\n";
      }
    }
  }
  const size_t reported_steps =
    (input.explicit_tt || input.explicit_full) ? steps : implicit_steps;
  std::cout << std::setprecision(12)
            << "explicit_tt=" << input.explicit_tt
            << " explicit_full=" << input.explicit_full
            << " implicit_tt=" << input.implicit_tt
            << " theta=" << input.theta << " a=" << a << " b=" << b
            << " steps=" << reported_steps << " time=" << time
            << " pulse_duration=" << input.pulse_duration;
  if (input.explicit_tt || input.implicit_tt)
  {
    std::cout << " operator_error=" << operator_error;
  }
  if (input.explicit_tt && input.explicit_full)
  {
    std::cout << " scheme_difference=" << explicit_difference
              << " max_scheme_difference=" << max_explicit_difference;
  }
  if (input.explicit_tt)
  {
    std::cout << " tt_l2_error=" << l2_error;
  }
  if (input.explicit_full)
  {
    std::cout << " full_l2_error=" << full_l2_error;
  }
  if (input.implicit_tt)
  {
    std::cout << " implicit_method=" << input.implicit_method
              << " implicit_cfl=" << input.implicit_cfl
              << " implicit_substeps=" << input.implicit_substeps
              << " implicit_steps=" << implicit_steps
              << " implicit_l2_error=" << implicit_l2_error
              << " max_implicit_residual=" << max_implicit_residual
              << " amen_solve_attempts=" << amen_solve_attempts
              << " amen_retried_steps=" << amen_retried_steps
              << " implicit_runtime_seconds=" << implicit_runtime_seconds;
  }
  if (input.explicit_tt && input.implicit_tt)
  {
    std::cout << " explicit_tt_implicit_difference=" << explicit_tt_implicit_difference;
  }
  if (input.explicit_full && input.implicit_tt)
  {
    std::cout << " explicit_full_implicit_difference=" << explicit_full_implicit_difference;
  }
  if (input.explicit_tt || input.implicit_tt)
  {
    std::cout << " tt_compression_seconds=" << tt_compression_seconds;
  }
  if (input.explicit_tt)
  {
    std::cout << " tt_runtime_seconds=" << tt_runtime_seconds;
  }
  if (input.explicit_full)
  {
    std::cout << " full_runtime_seconds=" << full_runtime_seconds;
  }
  std::cout
            << " solution_norm=" << final_norm
            << " l2_error=" << l2_error
            << " relative_l2_error=" << relative_l2_error << '\n';
  if constexpr (not tensor_fem::is_tensorfem_ci())
  {
    std::cout << "Wrote example_advection.mesh and example_advection.gf\n";
  }
  boba::finalize();
  return 0;
}
