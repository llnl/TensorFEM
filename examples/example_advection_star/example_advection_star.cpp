// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection_star.cpp
 * @brief Upwind DG advection on the five-patch star mesh using a block TT operator.
 */

#include "star_advection.hpp"
#include "../../include/tensorfem/tensor_fem_explicit.hpp"
#include "../../include/tensorfem/glvis_time_series.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace
{

struct Parameters
{
  size_t refinement = 0;
  size_t order = 1;
  double theta = std::acos(-1.0) / 4.0;
  double end_time = 0.1;
  double pulse_duration = 0.25;
  double cfl = 0.4;
  double implicit_cfl = 1.5;
  double max_l2_error = 0.0;
  double max_scheme_difference = 1.0e-8;
  double max_implicit_difference = 0.1;
  // One sweep and a checked residual keep stage solves inexpensive; the
  // internal AMEn tolerance need not be tighter than the acceptance guard.
  double amen_tolerance = 1.0e-2;
  double max_implicit_residual = 1.0e-2;
  size_t amen_initial_sweeps = 1;
  size_t amen_max_sweeps = 20;
  size_t amen_kickrank = 1;
  int amen_max_direct_solve_size = 800;
  std::string implicit_method = "sdirk2";
  bool explicit_tt = false;
  bool explicit_full = false;
  bool implicit_tt = false;
  bool visualize = false;
  size_t visualize_every = 1;
};

Parameters parse_parameters(int argc, char* argv[])
{
  Parameters input;
  boba::argparser args(argc, argv);
  args.add_optional_argument(input.refinement, "-r", "--refinement",
                             "Uniform refinements of the five-patch star mesh.");
  args.add_optional_argument(input.order, "-p", "--order", "DG polynomial order.");
  args.add_optional_argument(input.theta, "-t", "--theta", "Advection angle in radians.");
  args.add_optional_argument(input.end_time, "-T", "--end_time", "Final time.");
  args.add_optional_argument(input.pulse_duration, "-D", "--pulse_duration",
                             "Duration of the smooth inflow pulse.");
  args.add_optional_argument(input.cfl, "-C", "--cfl", "Explicit CFL scaling.");
  args.add_optional_argument(input.implicit_cfl, "-IC", "--implicit_cfl",
                             "Implicit CFL scaling.");
  args.add_optional_argument(input.max_l2_error, "-E", "--max_l2_error",
                             "Absolute L2 error limit; zero disables the check.");
  args.add_optional_argument(input.max_scheme_difference, "-S",
                             "--max_scheme_difference",
                             "Largest allowed full versus block TT difference.");
  args.add_optional_argument(input.max_implicit_difference, "-ID",
                             "--max_implicit_difference",
                             "Largest allowed implicit versus explicit difference.");
  args.add_optional_argument(input.implicit_method, "-im", "--implicit_method",
                             "Implicit scheme: sdirk2, midpoint, or backward_euler.");
  args.add_optional_argument(input.amen_tolerance, "-at", "--amen_tolerance",
                             "Block AMEn internal convergence tolerance (default 1e-2).");
  args.add_optional_argument(input.max_implicit_residual, "-ir",
                             "--max_implicit_residual",
                             "Maximum accepted block solve relative residual.");
  args.add_optional_argument(input.amen_initial_sweeps, "-ais",
                             "--amen_initial_sweeps",
                             "Block AMEn sweeps on the first attempt.");
  args.add_optional_argument(input.amen_max_sweeps, "-as", "--amen_max_sweeps",
                             "Maximum block AMEn sweeps after retries.");
  args.add_optional_argument(input.amen_kickrank, "-ak", "--amen_kickrank",
                             "Block AMEn residual enrichment rank (default 1).");
  args.add_optional_argument(input.amen_max_direct_solve_size, "-ads",
                             "--amen_max_direct_solve_size",
                             "Largest block AMEn local system solved densely.");
  args.add_optional_argument(input.explicit_tt, "-et", "--explicit_tt",
                             "Run block tensor-train SSP RK3.");
  args.add_optional_argument(input.explicit_full, "-ef", "--explicit_full",
                             "Run the full MFEM-reference SSP RK3.");
  args.add_optional_argument(input.implicit_tt, "-it", "--implicit_tt",
                             "Run implicit block tensor-train advection with AMEn.");
  args.add_optional_argument(input.visualize, "-v", "--visualize",
                             "Show enabled schemes during time stepping in GLVis.");
  args.add_optional_argument(input.visualize_every, "-ve", "--visualize_every",
                             "Show every Nth time step in GLVis (default 1).");
  args.parse_check();
  if (!input.explicit_tt && !input.explicit_full && !input.implicit_tt)
  {
    input.explicit_tt = true;
    input.explicit_full = true;
    input.implicit_tt = true;
  }
  boba_always_assert(input.order <= 4, "DG order must be at most 4.");
  boba_always_assert(std::isfinite(input.theta), "Theta must be finite.");
  boba_always_assert(std::isfinite(input.end_time) && input.end_time > 0.0,
                     "End time must be finite and positive.");
  boba_always_assert(std::isfinite(input.pulse_duration) &&
                     input.pulse_duration > 0.0,
                     "Pulse duration must be finite and positive.");
  boba_always_assert(std::isfinite(input.cfl) && input.cfl > 0.0 &&
                     input.cfl <= 1.0, "CFL must lie in (0, 1].");
  boba_always_assert(std::isfinite(input.implicit_cfl) &&
                     input.implicit_cfl > 0.0,
                     "Implicit CFL must be finite and positive.");
  boba_always_assert(std::isfinite(input.max_l2_error) &&
                     input.max_l2_error >= 0.0,
                     "L2 error limit must be finite and nonnegative.");
  boba_always_assert(std::isfinite(input.max_scheme_difference) &&
                     input.max_scheme_difference >= 0.0,
                     "Scheme difference limit must be finite and nonnegative.");
  boba_always_assert(std::isfinite(input.max_implicit_difference) &&
                     input.max_implicit_difference >= 0.0,
                     "Implicit difference limit must be finite and nonnegative.");
  boba_always_assert(std::isfinite(input.amen_tolerance) &&
                     input.amen_tolerance > 0.0,
                     "Block AMEn tolerance must be finite and positive.");
  boba_always_assert(std::isfinite(input.max_implicit_residual) &&
                     input.max_implicit_residual > 0.0,
                     "Block AMEn residual limit must be finite and positive.");
  boba_always_assert(input.amen_initial_sweeps > 0 &&
                     input.amen_initial_sweeps <= input.amen_max_sweeps,
                     "Block AMEn sweep limits are invalid.");
  boba_always_assert(input.amen_kickrank > 0 &&
                     input.amen_max_direct_solve_size > 0,
                     "Block AMEn enrichment and dense limit must be positive.");
  boba_always_assert(input.implicit_method == "sdirk2" ||
                     input.implicit_method == "midpoint" ||
                     input.implicit_method == "backward_euler",
                     "Unknown implicit method.");
  boba_always_assert(input.visualize_every > 0,
                     "Visualization cadence must be positive.");
  return input;
}

/** Smallest straight element edge, used for a conservative explicit time step. */
double minimum_edge_length(const mfem::Mesh& mesh)
{
  double minimum = std::numeric_limits<double>::infinity();
  for (int element = 0; element < mesh.GetNE(); ++element)
  {
    mfem::Array<int> vertices;
    mesh.GetElementVertices(element, vertices);
    boba_always_assert_equal(vertices.Size(), 4,
                             "The star mesh must contain quadrilateral elements.");
    for (int i = 0; i < vertices.Size(); ++i)
    {
      const double* first = mesh.GetVertex(vertices[i]);
      const double* second = mesh.GetVertex(vertices[(i + 1) % vertices.Size()]);
      const double dx = second[0] - first[0];
      const double dy = second[1] - first[1];
      minimum = std::min(minimum, std::hypot(dx, dy));
    }
  }
  boba_always_assert(std::isfinite(minimum) && minimum > 0.0,
                     "The star mesh has an invalid edge length.");
  return minimum;
}

} // namespace

int main(int argc, char* argv[])
{
  boba::init();
  const Parameters input = parse_parameters(argc, argv);
  const double a = std::cos(input.theta);
  const double b = std::sin(input.theta);
  mfem::Mesh mesh("examples/meshes/star_nurbs.mesh", 1, 0, true);
  for (size_t level = 0; level < input.refinement; ++level)
  {
    mesh.UniformRefinement();
  }
  boba_always_assert(mesh.NURBSext != nullptr,
                     "The star mesh must contain NURBS patches.");
  const size_t patch_count = static_cast<size_t>(mesh.NURBSext->GetNP());
  boba_always_assert(patch_count > 0, "The star mesh has no NURBS patches.");
  // Give MFEM's DG face integrator a nodal geometry space for the NURBS mesh.
  mesh.SetCurvature(3);
  mfem::DG_FECollection collection(static_cast<int>(input.order), 2,
                                    mfem::BasisType::GaussLegendre);
  mfem::FiniteElementSpace fes(&mesh, &collection);
  const star_advection::PatchLayout layout(mesh, fes, input.order, patch_count);
  const star_advection::BoundarySegments boundary(mesh);

  mfem::VectorFunctionCoefficient velocity(2,
    [a, b](const mfem::Vector&, mfem::Vector& value)
    {
      value(0) = a;
      value(1) = b;
    });
  auto advection = tensor_fem::assemble_nonconservative_dg_advection_matrix(
    fes, velocity);
  mfem::ConstantCoefficient one(1.0);
  auto mass = tensor_fem::Mass_matrix_core(fes, one);
  // Every wall has unit pulse amplitude. The upwind flux selects inflow faces,
  // and the time steppers multiply this source by the common pulse envelope.
  auto source_mfem = tensor_fem::inflow_boundary_vector_core(fes, velocity,
                                                              one);
  tensor_fem::apply_inverse_dg_mass_to_vector(fes, mass, source_mfem);
  auto source_blocks = star_advection::split_vector(source_mfem, layout);
  auto source_tt = star_advection::compress_blocks(source_blocks, layout);
  star_advection::Vector source_full =
    tensor_fem::vector_to_boba_vector(source_mfem);

  star_advection::OperatorSetupStats setup;
  auto block_operator = star_advection::assemble_patch_operator(
    fes, mass, advection, layout, setup);
  const double setup_seconds = setup.assembly_seconds + setup.compression_seconds;
  boba_always_assert(block_operator.nonzero_blocks > layout.patches,
                     "The star operator must couple neighboring patches.");
  const star_advection::FullOperator full_operator{fes, mass, advection};

  // A fixed probe checks the complete block layout, including interpatch flux.
  mfem::Vector probe_mfem(fes.GetVSize());
  for (int i = 0; i < fes.GetVSize(); ++i)
  {
    probe_mfem(i) = std::sin(0.17 * static_cast<double>(i + 1));
  }
  star_advection::Vector probe_full =
    tensor_fem::vector_to_boba_vector(probe_mfem);
  auto probe_tt = star_advection::compress_blocks(
    star_advection::split_vector(probe_mfem, layout), layout);
  const auto reference_update = full_operator * probe_full;
  const auto block_update = star_advection::join_vector(
    block_operator * probe_tt, layout);
  const double operator_error = boba::norm_difference_inf(reference_update,
                                                           block_update);
  boba_always_assert(operator_error < 1.0e-8,
                     "Block TT operator differs from the MFEM DG update.");

  star_advection::BlockTrain tt_state(layout.patches);
  star_advection::BlockTrain implicit_state(layout.patches);
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    tt_state(patch).resize({layout.mode_size, layout.mode_size});
    tt_state(patch).fill_with_zeros();
    implicit_state(patch).resize({layout.mode_size, layout.mode_size});
    implicit_state(patch).fill_with_zeros();
    implicit_state(patch).svd_tolerance_absolute = 0.0;
  }
  star_advection::Vector full_state({static_cast<size_t>(fes.GetVSize())});
  full_state.fill_with_zeros();
  tensor_fem::GLVisTimeSeries tt_visualizer(
    mesh, "Star advection explicit TT", input.visualize && input.explicit_tt,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries full_visualizer(
    mesh, "Star advection explicit full", input.visualize && input.explicit_full,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries implicit_visualizer(
    mesh, "Star advection implicit TT", input.visualize && input.implicit_tt,
    input.visualize_every);
  // The block TT is decompressed only when its window requests a frame.
  const auto show_vector = [&](tensor_fem::GLVisTimeSeries& visualizer,
                               const star_advection::Vector& state,
                               double time, size_t step, bool final)
  {
    if (!visualizer.wants_frame(step, final)) { return; }
    mfem::GridFunction gf(&fes);
    auto values = state.const_view();
    for (int i = 0; i < fes.GetVSize(); ++i)
    {
      gf(i) = values(static_cast<size_t>(i));
    }
    visualizer.show(gf, time, step, final);
  };
  const auto show_block = [&](tensor_fem::GLVisTimeSeries& visualizer,
                              const star_advection::BlockTrain& state,
                              double time, size_t step, bool final)
  {
    if (!visualizer.wants_frame(step, final)) { return; }
    show_vector(visualizer, star_advection::join_vector(state, layout),
                time, step, final);
  };
  show_block(tt_visualizer, tt_state, 0.0, 0, false);
  show_vector(full_visualizer, full_state, 0.0, 0, false);
  show_block(implicit_visualizer, implicit_state, 0.0, 0, false);
  const auto pulse = [&input](double time)
  {
    return star_advection::time_pulse(time, input.pulse_duration);
  };
  const double speed_sum = std::abs(a) + std::abs(b);
  const double max_dt = input.cfl * minimum_edge_length(mesh) /
    ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum);
  double time = 0.0;
  size_t steps = 0;
  double max_scheme_difference = 0.0;
  double tt_seconds = 0.0, full_seconds = 0.0;
  while ((input.explicit_tt || input.explicit_full) && time < input.end_time)
  {
    const double remaining = input.end_time - time;
    const double dt = std::min(max_dt, remaining);
    if (input.explicit_tt)
    {
      const auto start = std::chrono::steady_clock::now();
      tensor_fem::step_ssp_rk3(block_operator, source_tt, time, dt,
                               pulse, tt_state);
      tt_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    }
    if (input.explicit_full)
    {
      const auto start = std::chrono::steady_clock::now();
      tensor_fem::step_ssp_rk3(full_operator, source_full, time, dt,
                               pulse, full_state);
      full_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    }
    if (input.explicit_tt && input.explicit_full)
    {
      const double difference = boba::norm_difference_inf(
        star_advection::join_vector(tt_state, layout), full_state);
      max_scheme_difference = std::max(max_scheme_difference, difference);
      boba_always_assert(difference <= input.max_scheme_difference,
                         "Block TT and full solutions differ after a step.");
    }
    time = remaining <= max_dt ? input.end_time : time + dt;
    ++steps;
    const bool final = time >= input.end_time;
    show_block(tt_visualizer, tt_state, time, steps, final);
    show_vector(full_visualizer, full_state, time, steps, final);
  }

  star_advection::ImplicitRunStats implicit_run;
  if (input.implicit_tt)
  {
    const tensor_fem::AMEnSolveOptions options{
      .convergence_tolerance = input.amen_tolerance,
      .max_relative_residual = input.max_implicit_residual,
      .initial_sweeps = input.amen_initial_sweeps,
      .max_sweeps = input.amen_max_sweeps,
      .kickrank = input.amen_kickrank,
      .max_direct_solve_size = input.amen_max_direct_solve_size,
    };
    tensor_fem::CheckedAMEnBlockSolver solver(options, 1729);
    const auto method = input.implicit_method == "sdirk2" ?
      tensor_fem::LinearImplicitMethod::sdirk2 :
      input.implicit_method == "midpoint" ?
      tensor_fem::LinearImplicitMethod::midpoint :
      tensor_fem::LinearImplicitMethod::backward_euler;
    const double implicit_max_dt = input.implicit_cfl *
      minimum_edge_length(mesh) /
      ((2.0 * static_cast<double>(input.order) + 1.0) * speed_sum);
    implicit_run = star_advection::run_implicit(
      block_operator, layout, source_tt, implicit_state, solver, method,
      input.end_time, implicit_max_dt, pulse,
      [&](double step_time, size_t step, const star_advection::BlockTrain& state)
      {
        show_block(implicit_visualizer, state, step_time, step,
                   step_time >= input.end_time);
      });
  }
  if (!input.explicit_tt && !input.explicit_full)
  {
    time = input.end_time;
  }

  const auto tt_final = input.explicit_tt ?
    star_advection::join_vector(tt_state, layout) : star_advection::Vector{};
  const auto implicit_final = input.implicit_tt ?
    star_advection::join_vector(implicit_state, layout) : star_advection::Vector{};
  double tt_implicit_difference = 0.0;
  double full_implicit_difference = 0.0;
  if (input.explicit_tt && input.implicit_tt)
  {
    tt_implicit_difference = boba::norm_difference_inf(tt_final,
                                                        implicit_final);
    boba_always_assert(tt_implicit_difference <= input.max_implicit_difference,
                       "Explicit block TT and implicit block TT differ too much.");
  }
  if (input.explicit_full && input.implicit_tt)
  {
    full_implicit_difference = boba::norm_difference_inf(full_state,
                                                          implicit_final);
    boba_always_assert(full_implicit_difference <= input.max_implicit_difference,
                       "Full and implicit block TT solutions differ too much.");
  }
  const auto& final_state = input.explicit_tt ? tt_final :
                            input.explicit_full ? full_state : implicit_final;
  mfem::GridFunction grid_function(&fes);
  auto final_view = final_state.const_view();
  for (int i = 0; i < fes.GetVSize(); ++i)
  {
    grid_function(i) = final_view(static_cast<size_t>(i));
  }
  mfem::FunctionCoefficient exact([&](const mfem::Vector& point)
  {
    return boundary.exact_solution(point(0), point(1), time, a, b,
                                   input.pulse_duration);
  });
  const mfem::IntegrationRule* rules[mfem::Geometry::NumGeom] = {};
  rules[mfem::Geometry::SQUARE] =
    &mfem::IntRules.Get(mfem::Geometry::SQUARE, 32);
  auto error_for = [&](const star_advection::Vector& state)
  {
    mfem::GridFunction candidate(&fes);
    auto values = state.const_view();
    for (int i = 0; i < fes.GetVSize(); ++i)
    {
      candidate(i) = values(static_cast<size_t>(i));
    }
    return candidate.ComputeL2Error(exact, rules);
  };
  const double l2_error = grid_function.ComputeL2Error(exact, rules);
  const double tt_l2_error = input.explicit_tt ? error_for(tt_final) : 0.0;
  const double full_l2_error = input.explicit_full ? error_for(full_state) : 0.0;
  const double implicit_l2_error = input.implicit_tt ? error_for(implicit_final) : 0.0;
  boba_always_assert(std::isfinite(l2_error) &&
                     (!input.explicit_tt || std::isfinite(tt_l2_error)) &&
                     (!input.explicit_full || std::isfinite(full_l2_error)) &&
                     (!input.implicit_tt || std::isfinite(implicit_l2_error)),
                     "Every enabled scheme must have a finite L2 error.");
  if (input.max_l2_error > 0.0)
  {
    boba_always_assert((!input.explicit_tt || tt_l2_error <= input.max_l2_error) &&
                       (!input.explicit_full || full_l2_error <= input.max_l2_error) &&
                       (!input.implicit_tt || implicit_l2_error <= input.max_l2_error),
                       "A scheme's L2 error exceeds the requested limit.");
  }
  if constexpr (!tensor_fem::is_tensorfem_ci())
  {
    std::ofstream mesh_file("example_advection_star.mesh");
    boba_always_assert(mesh_file.good(), "Cannot write the star mesh file.");
    mesh.Print(mesh_file);
    grid_function.Save("example_advection_star.gf");
  }
  std::cout << std::setprecision(12)
            << "explicit_tt=" << input.explicit_tt
            << " explicit_full=" << input.explicit_full
            << " implicit_tt=" << input.implicit_tt
            << " theta=" << input.theta
            << " patches=" << layout.patches
            << " elements=" << mesh.GetNE()
            << " block_nonzeros=" << block_operator.nonzero_blocks
            << " steps=" << steps
            << " time=" << time
            << " operator_error=" << operator_error
            << " max_scheme_difference=" << max_scheme_difference
            << " tt_implicit_difference=" << tt_implicit_difference
            << " full_implicit_difference=" << full_implicit_difference
            << " tt_l2_error=" << tt_l2_error
            << " full_l2_error=" << full_l2_error
            << " implicit_l2_error=" << implicit_l2_error
            << " l2_error=" << l2_error
            << " setup_seconds=" << setup_seconds
            << " block_assembly_seconds=" << setup.assembly_seconds
            << " tt_compression_seconds=" << setup.compression_seconds
            << " operator_entries=" << setup.sparse_entries
            << " reduced_unfolding_entries=" << setup.reduced_unfolding_entries
            << " max_active_rows=" << setup.max_active_rows
            << " max_active_cols=" << setup.max_active_cols
            << " max_operator_rank=" << setup.max_rank
            << " tt_seconds=" << tt_seconds
            << " full_seconds=" << full_seconds
            << " implicit_method=" << input.implicit_method
            << " implicit_steps=" << implicit_run.steps
            << " amen_solve_attempts=" << implicit_run.solve_attempts
            << " amen_retried_steps=" << implicit_run.retried_steps
            << " max_implicit_residual=" << implicit_run.max_relative_residual
            << " implicit_seconds=" << implicit_run.runtime_seconds << '\n';
  boba::finalize();
  return 0;
}
