// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_problem.hpp"

#include <cmath>
#include <string>

namespace advection_example
{

/** @brief Command-line choices for the model, schemes, and acceptance checks. */
struct Parameters
{
  size_t resolution = 8;
  size_t order = 1;
  double theta = std::acos(-1.0) / 4.0;
  double end_time = 0.5;
  double function_duration = 0.25;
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
  size_t visualize_every = 1;
};

/**
 * @brief Parse and validate the example options.
 *
 * When no scheme flag is supplied, enables both explicit schemes and the
 * implicit tensor-train scheme so their final states can be compared.
 */
inline Parameters parse_parameters(int argc, char* argv[])
{
  Parameters input;
  boba::argparser args(argc, argv);
  args.add_optional_argument(input.resolution, "-n", "--resolution", "Elements in each direction.");
  args.add_optional_argument(input.order, "-p", "--order", "DG polynomial order.");
  args.add_optional_argument(input.theta, "-t", "--theta", "Advection angle in radians.");
  args.add_optional_argument(input.end_time, "-T", "--end_time", "Final time.");
  args.add_optional_argument(input.function_duration, "-D", "--function_duration",
                             "Duration of the prescribed time function.");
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
                             "Show enabled schemes during time stepping in GLVis.");
  args.add_optional_argument(input.visualize_every, "-ve", "--visualize_every",
                             "Show every Nth time step in GLVis (default 1).");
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
  boba_always_assert(std::isfinite(input.function_duration) && input.function_duration > 0.0,
                     "Function duration must be finite and positive.");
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
  boba_always_assert(input.visualize_every > 0,
                     "Visualization cadence must be positive.");
  return input;
}

} // namespace advection_example
