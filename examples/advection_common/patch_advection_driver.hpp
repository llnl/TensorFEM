// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file patch_advection_driver.hpp
 * @brief Shared driver for DG advection with prescribed values on NURBS patch meshes.
 *
 * Used by the five-patch star (star_nurbs.mesh), the 32-patch square with
 * curved interior interfaces (circle_box.mesh), the 16-patch square
 * with straight interfaces (empty_box.mesh), and the 49-patch Cartesian square
 * (block_cartesian.mesh). Each example selects its mesh
 * and defaults; this driver supplies boundary conditions, time stepping,
 * exact-solution checks, and comparisons with the full discretization.
 */

#pragma once

#include "patch_advection.hpp"
#include "../../include/tensorfem/tensor_fem_explicit.hpp"
#include "../../include/tensorfem/glvis_time_series.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace patch_advection
{

struct Parameters
{
  size_t refinement = 0;
  size_t order = 1;
  double theta = std::acos(-1.0) / 4.0;
  double end_time = 0.1;
  double function_duration = 0.25;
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
  std::string bc_type = "bump";
  bool explicit_tt = false;
  bool explicit_full = false;
  bool implicit_tt = false;
  bool visualize = false;
  size_t visualize_every = 1;
};

inline Parameters parse_parameters(int argc, char* argv[], Parameters input)
{
  boba::argparser args(argc, argv);
  args.add_optional_argument(input.refinement, "-r", "--refinement",
                             "Uniform refinements of the mesh patches.");
  args.add_optional_argument(input.order, "-p", "--order", "DG polynomial order.");
  args.add_optional_argument(input.theta, "-t", "--theta", "Advection angle in radians.");
  args.add_optional_argument(input.end_time, "-T", "--end_time", "Final time.");
  args.add_optional_argument(input.function_duration, "-D", "--function_duration",
                             "Duration of the prescribed time function.");
  args.add_optional_argument(input.bc_type, "-bc", "--bc_type",
                             "Boundary condition: bump (default) or wall_source.");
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
  boba_always_assert(input.bc_type == "bump" || input.bc_type == "wall_source",
                     "Boundary condition must be bump or wall_source.");
  boba_always_assert(std::isfinite(input.theta), "Theta must be finite.");
  boba_always_assert(std::isfinite(input.end_time) && input.end_time > 0.0,
                     "End time must be finite and positive.");
  boba_always_assert(std::isfinite(input.function_duration) &&
                     input.function_duration > 0.0,
                     "Function duration must be finite and positive.");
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

/** Smallest element scale, including curved and skewed element interiors. */
inline double minimum_element_length(mfem::Mesh& mesh)
{
  double minimum = std::numeric_limits<double>::infinity();
  for (int element = 0; element < mesh.GetNE(); ++element)
  {
    mfem::Array<int> vertices;
    mesh.GetElementVertices(element, vertices);
    boba_always_assert_equal(vertices.Size(), 4,
                             "The mesh must contain quadrilateral elements.");
    for (int i = 0; i < vertices.Size(); ++i)
    {
      const double* first = mesh.GetVertex(vertices[i]);
      const double* second = mesh.GetVertex(vertices[(i + 1) % vertices.Size()]);
      const double dx = second[0] - first[0];
      const double dy = second[1] - first[1];
      minimum = std::min(minimum, std::hypot(dx, dy));
    }
    // A corner-to-corner edge can overestimate the width of a curved element.
    auto* transformation = mesh.GetElementTransformation(element);
    const auto& rule = mfem::IntRules.Get(mfem::Geometry::SQUARE,
                                         2 * transformation->OrderJ() + 2);
    for (int i = 0; i < rule.GetNPoints(); ++i)
    {
      transformation->SetIntPoint(&rule.IntPoint(i));
      minimum = std::min(minimum,
        transformation->Jacobian().CalcSingularvalue(1));
    }
  }
  boba_always_assert(std::isfinite(minimum) && minimum > 0.0,
                     "The mesh has an invalid element length.");
  return minimum;
}

/** Mesh-specific defaults and output names for the shared advection driver. */
struct MeshExample
{
  const char* mesh_path;
  const char* output_prefix;
  const char* title;
  Parameters defaults{};
};

inline int run(int argc, char* argv[], const MeshExample& example)
{
  boba::init();
  const Parameters input = parse_parameters(argc, argv, example.defaults);
  const double a = std::cos(input.theta);
  const double b = std::sin(input.theta);
  mfem::Mesh mesh(example.mesh_path, 1, 0, true);
  const BoundarySegments boundary(mesh, input.bc_type == "wall_source" ?
    advection_common::BoundaryCondition::wall_source : advection_common::BoundaryCondition::bump);
  for (size_t level = 0; level < input.refinement; ++level)
  {
    mesh.UniformRefinement();
  }
  boba_always_assert(mesh.NURBSext != nullptr,
                     "The mesh must contain NURBS patches.");
  const size_t patch_count = static_cast<size_t>(mesh.NURBSext->GetNP());
  boba_always_assert(patch_count > 0, "The mesh has no NURBS patches.");
  mfem::DG_FECollection collection(static_cast<int>(input.order), 2,
                                    mfem::BasisType::GaussLegendre);
  mfem::FiniteElementSpace fes(&mesh, &collection);
  const PatchLayout layout(mesh, fes, input.order, patch_count);
  // Capture patch membership before SetCurvature replaces the NURBS extension.
  // Give MFEM's DG face integrator a nodal geometry space for the NURBS mesh.
  mesh.SetCurvature(3);

  mfem::VectorFunctionCoefficient advection_coefficients(2,
    [a, b](const mfem::Vector&, mfem::Vector& value)
    {
      value(0) = a;
      value(1) = b;
    });
  auto advection = tensor_fem::assemble_nonconservative_dg_advection_matrix(
    fes, advection_coefficients);
  mfem::ConstantCoefficient one(1.0);
  auto mass = tensor_fem::Mass_matrix_core(fes, one);
  // The DG boundary matrix selects exterior faces. Time stepping applies
  // the common time function to this spatial boundary condition.
  mfem::FunctionCoefficient boundary_coefficient([&boundary](const mfem::Vector& point)
  {
    return boundary.spatial_function(point(0), point(1));
  });
  auto source_mfem = tensor_fem::inflow_boundary_vector_core(
    fes, advection_coefficients, boundary_coefficient);
  tensor_fem::apply_inverse_dg_mass_to_vector(fes, mass, source_mfem);
  auto source_blocks = split_vector(source_mfem, layout);
  auto source_tt = compress_blocks(source_blocks, layout);
  Vector source_full =
    tensor_fem::vector_to_boba_vector(source_mfem);

  OperatorSetupStats setup;
  auto block_operator = assemble_patch_operator(
    fes, mass, advection, layout, setup);
  const double setup_seconds = setup.assembly_seconds + setup.compression_seconds;
  boba_always_assert(block_operator.nonzero_blocks > layout.patches,
                     "The operator must couple neighboring patches.");
  const FullOperator full_operator{fes, mass, advection};

  // A fixed probe checks the complete block layout, including patch couplings.
  mfem::Vector probe_mfem(fes.GetVSize());
  for (int i = 0; i < fes.GetVSize(); ++i)
  {
    probe_mfem(i) = std::sin(0.17 * static_cast<double>(i + 1));
  }
  Vector probe_full =
    tensor_fem::vector_to_boba_vector(probe_mfem);
  auto probe_tt = compress_blocks(
    split_vector(probe_mfem, layout), layout);
  const auto reference_update = full_operator * probe_full;
  const auto block_update = join_vector(
    block_operator * probe_tt, layout);
  const double operator_error = boba::norm_difference_inf(reference_update,
                                                           block_update);
  boba_always_assert(operator_error < 1.0e-8,
                     "Block TT operator differs from the MFEM DG update.");

  BlockTrain tt_state(layout.patches);
  BlockTrain implicit_state(layout.patches);
  for (size_t patch = 0; patch < layout.patches; ++patch)
  {
    tt_state(patch).resize({layout.mode_size, layout.mode_size});
    tt_state(patch).fill_with_zeros();
    implicit_state(patch).resize({layout.mode_size, layout.mode_size});
    implicit_state(patch).fill_with_zeros();
    implicit_state(patch).svd_tolerance_absolute = 0.0;
  }
  Vector full_state({static_cast<size_t>(fes.GetVSize())});
  full_state.fill_with_zeros();
  tensor_fem::GLVisTimeSeries tt_visualizer(
    mesh, std::string(example.title) + " explicit TT", input.visualize && input.explicit_tt,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries full_visualizer(
    mesh, std::string(example.title) + " explicit full", input.visualize && input.explicit_full,
    input.visualize_every);
  tensor_fem::GLVisTimeSeries implicit_visualizer(
    mesh, std::string(example.title) + " implicit TT", input.visualize && input.implicit_tt,
    input.visualize_every);
  // The block TT is decompressed only when its window requests a frame.
  const auto show_vector = [&](tensor_fem::GLVisTimeSeries& visualizer,
                               const Vector& state,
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
                              const BlockTrain& state,
                              double time, size_t step, bool final)
  {
    if (!visualizer.wants_frame(step, final)) { return; }
    show_vector(visualizer, join_vector(state, layout),
                time, step, final);
  };
  const auto time_function = [&input](double time)
  {
    return boundary_time_function(time, input.function_duration);
  };
  const double coefficient_sum = std::abs(a) + std::abs(b);
  const double element_length = minimum_element_length(mesh);
  const double max_dt = input.cfl * element_length /
    ((2.0 * static_cast<double>(input.order) + 1.0) * coefficient_sum);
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
                               time_function, tt_state);
      tt_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    }
    if (input.explicit_full)
    {
      const auto start = std::chrono::steady_clock::now();
      tensor_fem::step_ssp_rk3(full_operator, source_full, time, dt,
                               time_function, full_state);
      full_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    }
    if (input.explicit_tt && input.explicit_full)
    {
      const double difference = boba::norm_difference_inf(
        join_vector(tt_state, layout), full_state);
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

  ImplicitRunStats implicit_run;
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
      element_length /
      ((2.0 * static_cast<double>(input.order) + 1.0) * coefficient_sum);
    implicit_run = run_implicit(
      block_operator, layout, source_tt, implicit_state, solver, method,
      input.end_time, implicit_max_dt, time_function,
      [&](double step_time, size_t step, const BlockTrain& state)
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
    join_vector(tt_state, layout) : Vector{};
  const auto implicit_final = input.implicit_tt ?
    join_vector(implicit_state, layout) : Vector{};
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
                                   input.function_duration);
  });
  const mfem::IntegrationRule* rules[mfem::Geometry::NumGeom] = {};
  rules[mfem::Geometry::SQUARE] =
    &mfem::IntRules.Get(mfem::Geometry::SQUARE, 32);
  auto error_for = [&](const Vector& state)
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
    std::ofstream mesh_file(std::string(example.output_prefix) + ".mesh");
    boba_always_assert(mesh_file.good(), "Cannot write the mesh file.");
    mesh.Print(mesh_file);
    grid_function.Save((std::string(example.output_prefix) + ".gf").c_str());
  }
  std::cout << std::setprecision(12)
            << "explicit_tt=" << input.explicit_tt
            << " explicit_full=" << input.explicit_full
            << " implicit_tt=" << input.implicit_tt
            << " theta=" << input.theta
            << " bc_type=" << input.bc_type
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

} // namespace patch_advection
