// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_problem.hpp"
#include "../../include/tensorfem/tensor_fem_explicit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace advection_example
{

using tensor_fem::right_hand_side;
using tensor_fem::step_ssp_rk3;

/** @brief Timing and agreement measurements for the explicit schemes. */
struct ExplicitRunStats
{
  double final_time = 0.0;
  size_t steps = 0;
  double tt_runtime_seconds = 0.0;
  double full_runtime_seconds = 0.0;
  double final_difference = 0.0;
  double max_difference = 0.0;
};

/**
 * @brief Run enabled explicit schemes to end_time on a shared time grid.
 *
 * max_dt is a stability bound; the last step is shortened to hit end_time.
 * When both schemes run, their states are compared after every step. The
 * observer receives both states and the new time after each completed step.
 */
template<class TTOperator, class Train, class FullOperator, class FullVector,
         class TimeFunction, class Observer>
ExplicitRunStats run_explicit_advection(
  const TTOperator& tt_operator, const Train& tt_source, Train& tt_state,
  const FullOperator& full_operator, const FullVector& full_source,
  FullVector& full_state, bool run_tt, bool run_full,
  double end_time, double max_dt, TimeFunction&& time_function, Observer&& observe)
{
  boba_always_assert(std::isfinite(max_dt) && max_dt > 0.0,
                     "The explicit time step must be finite and positive.");
  ExplicitRunStats stats;
  while (stats.final_time < end_time)
  {
    const double remaining = end_time - stats.final_time;
    const double dt = std::min(max_dt, remaining);
    if (run_tt)
    {
      const auto step_start = std::chrono::steady_clock::now();
      step_ssp_rk3(tt_operator, tt_source, stats.final_time, dt, time_function, tt_state);
      stats.tt_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
    }
    if (run_full)
    {
      const auto step_start = std::chrono::steady_clock::now();
      step_ssp_rk3(full_operator, full_source, stats.final_time, dt,
                   time_function, full_state);
      stats.full_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
    }
    if (run_tt && run_full)
    {
      stats.final_difference = boba::norm_difference_inf(
        boba::flatten(tt_state.decompress()), full_state);
      stats.max_difference = std::max(stats.max_difference, stats.final_difference);
      boba_always_assert_le(stats.final_difference,
                            1.0e-8 * (1.0 + boba::norm_inf(full_state)),
                            "Tensor train and full solutions differ at a time step.");
    }
    stats.final_time = remaining <= max_dt ? end_time : stats.final_time + dt;
    ++stats.steps;
    observe(stats.final_time, stats.steps, tt_state, full_state);
  }
  return stats;
}

} // namespace advection_example
