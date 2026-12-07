// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_problem.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace advection_example
{

/** @brief Timing, AMEn attempts, and largest accepted stage residual. */
struct ImplicitRunStats
{
  size_t steps = 0;
  size_t amen_solve_attempts = 0;
  size_t amen_retried_steps = 0;
  double max_relative_residual = 0.0;
  double runtime_seconds = 0.0;
};

/**
 * @brief Run implicit tensor-train advection to end_time on its own time grid.
 *
 * The time function supplies prescribed values to each stage. max_dt bounds each
 * step and the last step is shortened to reach end_time. A step counts as
 * retried if any of its AMEn stage solves needed another attempt. The
 * observer receives the accepted state and time after each step.
 */
template<class Operator, class Matrix, class Train, class TimeFunction,
         class Observer>
ImplicitRunStats run_implicit_advection(
  const Operator& spatial_operator, const Matrix& identity,
  const Train& source, Train& state,
  tensor_fem::CheckedAMEnSolver& amen_solver,
  tensor_fem::LinearImplicitMethod method,
  double end_time, double max_dt, TimeFunction&& time_function, Observer&& observe)
{
  boba_always_assert(std::isfinite(max_dt) && max_dt > 0.0,
                     "The implicit time step must be finite and positive.");
  ImplicitRunStats stats;
  double time = 0.0;
  auto function_at = [&](double source_time)
  {
    auto boundary_values = source;
    boundary_values *= time_function(source_time);
    return boundary_values;
  };
  while (time < end_time)
  {
    const double remaining = end_time - time;
    const double dt = std::min(max_dt, remaining);
    const auto step_start = std::chrono::steady_clock::now();
    bool step_retried = false;
    auto solve_stage = [&](const Matrix& lhs, Train rhs,
                           const Train* initial_guess)
    {
      tensor_fem::AMEnSolveDiagnostics diagnostics;
      auto result = amen_solver.solve(lhs, std::move(rhs), initial_guess,
                                      diagnostics);
      stats.amen_solve_attempts += diagnostics.attempts;
      stats.max_relative_residual = std::max(stats.max_relative_residual,
                                              diagnostics.relative_residual);
      step_retried = step_retried || diagnostics.retried;
      return result;
    };
    const Train* first_guess = stats.steps == 0 ? nullptr : &state;
    state = tensor_fem::step_linear_implicit(
      spatial_operator, identity, state, time, dt,
      method, function_at, solve_stage, first_guess);
    if (step_retried) { ++stats.amen_retried_steps; }
    stats.runtime_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - step_start).count();
    time = remaining <= max_dt ? end_time : time + dt;
    ++stats.steps;
    observe(time, stats.steps, state);
  }
  return stats;
}

} // namespace advection_example
