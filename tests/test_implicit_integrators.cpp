// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief Verify implicit stage contracts, temporal order, and mass/coupled adapters.
 *
 * Exact nonlinear and coupled stage solves isolate integrator error from solver
 * error. Analytic ODE solutions supply convergence references; equivalent mass
 * and mass-inverted equations check adapter consistency to 1e-14 roundoff.
 */

#include "../examples/common.hpp"

using Method = tensor_fem::ImplicitMethod;

/**
 * @brief Return the method's absolute error for u' = -u^2 at t = 0.5.
 *
 * Starts at u(0) = 1, whose exact solution is 1 / (1 + t). max_dt bounds the
 * steps; the final step is shortened to land at 0.5. Each stage is solved exactly.
 */
double nonlinear_error(Method method, double max_dt)
{
  // The positive root of dt * stage^2 + stage = base is rationalized to avoid
  // cancellation when dt is small; no nonlinear iteration tolerance enters.
  auto solve_stage = [](const double& base, double, double dt, const double*)
  {
    return 2.0 * base / (1.0 + std::sqrt(1.0 + 4.0 * dt * base));
  };
  double state = 1.0;
  double time = 0.0;
  while (time < 0.5)
  {
    const double dt = std::min(max_dt, 0.5 - time);
    state = tensor_fem::step_implicit(state, time, dt, method, solve_stage);
    time = std::min(0.5, time + dt);
  }
  return std::abs(state - 1.0 / 1.5);
}

/** @brief Minimal position/velocity state for a caller-defined coupled stage solve. */
struct CoupledState
{
  double position = 1.0;
  double velocity = 0.0;

  /** @brief Accumulate a stage contribution into both components and return this state. */
  CoupledState& operator+=(const CoupledState& rhs)
  {
    position += rhs.position;
    velocity += rhs.velocity;
    return *this;
  }

  /** @brief Apply a stage coefficient to both components and return this state. */
  CoupledState& operator*=(double factor)
  {
    position *= factor;
    velocity *= factor;
    return *this;
  }
};

/** @brief Run the implicit integrator checks and return the shared pass/fail status. */
int main()
{
  boba::init();
  bool check = true;
  const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
  for (Method method : {Method::backward_euler, Method::midpoint, Method::sdirk2})
  {
    // A shortened step must determine both stage times and diagonal coefficients.
    const double dt = 0.037;
    const double coefficient = dt * (method == Method::sdirk2 ? gamma :
                                    method == Method::midpoint ? 0.5 : 1.0);
    std::vector<double> times, coefficients;
    bool guesses_valid = true;
    auto solve_stage = [&](const double& base, double time, double stage_dt,
                           const double* guess)
    {
      guesses_valid = guesses_valid && (times.empty() ? guess == nullptr : guess != nullptr);
      times.push_back(time);
      coefficients.push_back(stage_dt);
      return base / (1.0 + stage_dt);
    };
    const double value = tensor_fem::step_implicit(1.0, 0.2, dt, method, solve_stage);
    pass_or_fail_bool(check, std::isfinite(value) && guesses_valid);
    pass_or_fail_bool(check, times.size() == (method == Method::sdirk2 ? 2U : 1U));
    pass_or_fail(check, times.front() - (0.2 + coefficient), 1.0e-14);
    for (double stage_dt : coefficients)
    {
      pass_or_fail(check, stage_dt - coefficient, 1.0e-14);
    }
    if (method == Method::sdirk2)
    {
      pass_or_fail(check, times.back() - (0.2 + dt), 1.0e-14);
    }

    // Halving dt should approach ratios 2 and 4; lower bounds allow finite-step
    // effects. The shortened-step bounds reflect each method's truncation order.
    const double ratio = nonlinear_error(method, 0.05) / nonlinear_error(method, 0.025);
    pass_or_fail_bool(check, ratio > (method == Method::backward_euler ? 1.8 : 3.6));
    const double max_error = method == Method::backward_euler ? 0.01 : 0.001;
    pass_or_fail(check, nonlinear_error(method, 0.037), max_error);

    // M = 2 and K = -0.6 agree with the mass-inverted system A = -0.3.
    auto function_at = [](double time) { return std::sin(time); };
    auto inverted_function = [&](double time) { return 0.5 * function_at(time); };
    auto solve_linear = [](const double& lhs, double rhs, const double*) { return rhs / lhs; };
    const double mass_form = tensor_fem::step_linear_implicit_mass(
      -0.6, 2.0, 1.0, 0.2, dt, method, function_at, solve_linear);
    const double inverted = tensor_fem::step_linear_implicit(
      -0.3, 1.0, 1.0, 0.2, dt, method, inverted_function, solve_linear);
    pass_or_fail(check, mass_form - inverted, 1.0e-14);
  }

  // Invert the two-component stage equations exactly for position' = velocity,
  // velocity' = -position. Their analytic solution is cos(t), -sin(t); the
  // 1e-4 bound allows second-order truncation at dt = 0.025, beyond roundoff.
  auto solve_coupled = [](const CoupledState& base, double, double dt, const CoupledState*)
  {
    return CoupledState{(base.position + dt * base.velocity) / (1.0 + dt * dt),
                        (base.velocity - dt * base.position) / (1.0 + dt * dt)};
  };
  for (Method method : {Method::midpoint, Method::sdirk2})
  {
    CoupledState state;
    for (size_t step = 0; step < 20; ++step)
    {
      state = tensor_fem::step_implicit(state, 0.025 * static_cast<double>(step),
                                      0.025, method, solve_coupled);
    }
    pass_or_fail(check, state.position - std::cos(0.5), 1.0e-4);
    pass_or_fail(check, state.velocity + std::sin(0.5), 1.0e-4);
  }

  boba::finalize();
  return final_check(check);
}
