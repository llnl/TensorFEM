// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "boba.hpp"

#include <utility>

namespace tensor_fem
{

namespace detail
{
/** @brief Round a completed stage when State provides round(), using its existing tolerances. */
template<class State>
void round_explicit_stage(State& state)
{
  if constexpr (requires { state.round(); })
  {
    state.round();
  }
}
} // namespace detail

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
 * @brief Advance u' = rhs(t, u) in place by one forward Euler step.
 *
 * The callback receives the time and a const state reference and returns an
 * owning State derivative. State must have value semantics, operator+=, and
 * scalar operator*=. Dense, TT, block, and caller-defined coupled states can
 * use this interface. If State provides round(), it is called after the update;
 * coupled states can use that method to round their components. The callback
 * controls any approximation of the derivative itself.
 *
 * @code
 * tensor_fem::step_forward_euler(rhs, time, dt, state);
 * @endcode
 */
template<class RHS, class State>
void step_forward_euler(RHS&& rhs, double time, double dt, State& state)
{
  State update = rhs(time, std::as_const(state));
  update *= dt;
  auto next_state = state;
  next_state += update;
  detail::round_explicit_stage(next_state);
  state = std::move(next_state);
}

/**
 * @brief Advance u' = rhs(t, u) in place by one third-order SSP RK step.
 *
 * Uses the same callback and state requirements as step_forward_euler. The
 * three RHS evaluations occur at time, time + dt, and time + dt / 2. States
 * providing round() are rounded after each stage to control intermediate ranks.
 */
template<class RHS, class State>
void step_ssp_rk3(RHS&& rhs, double time, double dt, State& state)
{
  State update = rhs(time, std::as_const(state));
  update *= dt;
  auto stage_one = state;
  stage_one += update;
  detail::round_explicit_stage(stage_one);

  update = rhs(time + dt, std::as_const(stage_one));
  update *= dt;
  auto stage_two = stage_one;
  stage_two += update;
  stage_two *= 0.25;
  auto old_state = state;
  old_state *= 0.75;
  stage_two += old_state;
  detail::round_explicit_stage(stage_two);

  update = rhs(time + 0.5 * dt, std::as_const(stage_two));
  update *= dt;
  auto next_state = stage_two;
  next_state += update;
  next_state *= 2.0 / 3.0;
  old_state = state;
  old_state *= 1.0 / 3.0;
  next_state += old_state;
  detail::round_explicit_stage(next_state);
  state = std::move(next_state);
}

/**
 * @brief Advance state in place by forward Euler for the linear RHS A u + p(t) f.
 *
 * time_function supplies p(t); source contains f. The adapter retains the
 * linear RHS rounding policy and delegates the update to the callback overload.
 */
template<class Operator, class State, class TimeFunction>
void step_forward_euler(const Operator& spatial_operator,
                        const State& source,
                        double time,
                        double dt,
                        TimeFunction&& time_function,
                        State& state)
{
  auto rhs = [&](double stage_time, const State& stage_state)
  {
    return right_hand_side(spatial_operator, source, stage_state,
                           stage_time, time_function);
  };
  step_forward_euler(rhs, time, dt, state);
}

/**
 * @brief Advance state in place by SSP RK3 for the linear RHS A u + p(t) f.
 *
 * time_function supplies p(t); source contains f. Each stage uses its own
 * time and retains linear RHS rounding through the callback overload.
 */
template<class Operator, class State, class TimeFunction>
void step_ssp_rk3(const Operator& spatial_operator,
                  const State& source,
                  double time,
                  double dt,
                  TimeFunction&& time_function,
                  State& state)
{
  auto rhs = [&](double stage_time, const State& stage_state)
  {
    return right_hand_side(spatial_operator, source, stage_state,
                           stage_time, time_function);
  };
  step_ssp_rk3(rhs, time, dt, state);
}

} // namespace tensor_fem
