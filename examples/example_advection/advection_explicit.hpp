// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_problem.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace advection_example
{

/**
 * @brief Evaluate A u + p(t) f for either a full vector or a tensor train.
 *
 * The source stores the spatial inflow contribution. Tensor-train results are
 * rounded after the operator and forcing terms are combined.
 */
template<class Operator, class State, class Pulse>
State right_hand_side(const Operator& spatial_operator,
                      const State& source,
                      const State& state,
                      double time,
                      Pulse&& pulse)
{
  auto result = spatial_operator * state;
  auto inflow = source;
  inflow *= pulse(time);
  result += inflow;
  if constexpr (requires { result.round(); })
  {
    result.round();
  }
  return result;
}

/**
 * @brief Advance the state in place by one third-order SSP Runge-Kutta step.
 *
 * Each stage evaluates the time-dependent inflow at its own stage time and
 * rounds tensor-train states to control intermediate ranks.
 */
template<class Operator, class State, class Pulse>
void step_ssp_rk3(const Operator& spatial_operator,
                  const State& source,
                  double time,
                  double dt,
                  Pulse&& pulse,
                  State& state)
{
  auto update = right_hand_side(spatial_operator, source, state, time, pulse);
  update *= dt;
  auto stage_one = state + update;
  if constexpr (requires { stage_one.round(); })
  {
    stage_one.round();
  }

  update = right_hand_side(spatial_operator, source, stage_one,
                           time + dt, pulse);
  update *= dt;
  auto stage_two = stage_one + update;
  stage_two *= 0.25;
  auto old_state = state;
  old_state *= 0.75;
  stage_two += old_state;
  if constexpr (requires { stage_two.round(); })
  {
    stage_two.round();
  }

  update = right_hand_side(spatial_operator, source, stage_two,
                           time + 0.5 * dt, pulse);
  update *= dt;
  auto next_state = stage_two + update;
  next_state *= 2.0 / 3.0;
  old_state = state;
  old_state *= 1.0 / 3.0;
  next_state += old_state;
  if constexpr (requires { next_state.round(); })
  {
    next_state.round();
  }
  state = std::move(next_state);
}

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
 * When both schemes run, their states are compared after every step.
 */
template<class TTOperator, class Train, class FullOperator, class FullVector,
         class Pulse>
ExplicitRunStats run_explicit_advection(
  const TTOperator& tt_operator, const Train& tt_source, Train& tt_state,
  const FullOperator& full_operator, const FullVector& full_source,
  FullVector& full_state, bool run_tt, bool run_full,
  double end_time, double max_dt, Pulse&& pulse)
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
      step_ssp_rk3(tt_operator, tt_source, stats.final_time, dt, pulse, tt_state);
      stats.tt_runtime_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - step_start).count();
    }
    if (run_full)
    {
      const auto step_start = std::chrono::steady_clock::now();
      step_ssp_rk3(full_operator, full_source, stats.final_time, dt,
                   pulse, full_state);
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
  }
  return stats;
}

} // namespace advection_example
