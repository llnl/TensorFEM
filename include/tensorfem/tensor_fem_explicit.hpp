// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "boba.hpp"

#include <utility>

namespace tensor_fem
{

/**
 * @brief Evaluate A u + p(t) f for either a full vector or a tensor train.
 *
 * The source stores the boundary-function contribution. Tensor-train results are
 * rounded after the operator and function terms are combined.
 */
template<class Operator, class State, class TimeFunction>
State right_hand_side(const Operator& spatial_operator,
                      const State& source,
                      const State& state,
                      double time,
                      TimeFunction&& time_function)
{
  auto result = spatial_operator * state;
  auto boundary_values = source;
  boundary_values *= time_function(time);
  result += boundary_values;
  if constexpr (requires { result.round(); })
  {
    result.round();
  }
  return result;
}

/**
 * @brief Advance the state in place by one third-order SSP Runge-Kutta step.
 *
 * Each stage evaluates the prescribed values at its own stage time and
 * rounds tensor-train states to control intermediate ranks.
 */
template<class Operator, class State, class TimeFunction>
void step_ssp_rk3(const Operator& spatial_operator,
                  const State& source,
                  double time,
                  double dt,
                  TimeFunction&& time_function,
                  State& state)
{
  auto update = right_hand_side(spatial_operator, source, state, time, time_function);
  update *= dt;
  auto stage_one = state + update;
  if constexpr (requires { stage_one.round(); })
  {
    stage_one.round();
  }

  update = right_hand_side(spatial_operator, source, stage_one,
                           time + dt, time_function);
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
                           time + 0.5 * dt, time_function);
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

} // namespace tensor_fem
