// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief Verify explicit stage times, temporal order, and supported state arithmetic.
 *
 * Analytic ODE solutions check integration independently of the wrappers; a
 * constant dense state checks TT/block updates and rounding. Stage identities
 * allow 1e-14 roundoff, while decompressed TT comparisons allow 1e-12.
 */

#include "../examples/common.hpp"

/** @brief Minimal coupled state demonstrating the integrators' value-semantics contract. */
struct Oscillator
{
  double position = 1.0;
  double velocity = 0.0;

  /** @brief Accumulate a stage contribution into both components and return this state. */
  Oscillator& operator+=(const Oscillator& rhs)
  {
    position += rhs.position;
    velocity += rhs.velocity;
    return *this;
  }

  /** @brief Apply a stage coefficient to both components and return this state. */
  Oscillator& operator*=(double factor)
  {
    position *= factor;
    velocity *= factor;
    return *this;
  }
};

/**
 * @brief Return Euler or SSP RK3's absolute error for u' = u^2 at t = 0.5.
 *
 * Starts at u(0) = 1 and uses steps equal time intervals. The exact value is 2;
 * stopping before the singularity at t = 1 isolates temporal discretization error.
 */
double nonlinear_error(bool rk3, size_t steps)
{
  double state = 1.0;
  const double dt = 0.5 / static_cast<double>(steps);
  auto rhs = [](double, const double& value) { return value * value; };
  for (size_t step = 0; step < steps; ++step)
  {
    const double time = static_cast<double>(step) * dt;
    if (rk3) { tensor_fem::step_ssp_rk3(rhs, time, dt, state); }
    else { tensor_fem::step_forward_euler(rhs, time, dt, state); }
  }
  return std::abs(state - 2.0);
}

/** @brief Run the explicit integrator checks and return the shared pass/fail status. */
int main()
{
  boba::init();
  bool check = true;

  // Integrating u' = t^2 checks stage times and the exact cubic integral for RK3.
  std::vector<double> times;
  auto timed_rhs = [&](double time, const double&)
  {
    times.push_back(time);
    return time * time;
  };
  double state = 2.0;
  tensor_fem::step_ssp_rk3(timed_rhs, 0.2, 0.1, state);
  pass_or_fail_bool(check, times.size() == 3);
  pass_or_fail(check, times.at(0) - 0.2, 1.0e-14);
  pass_or_fail(check, times.at(1) - 0.3, 1.0e-14);
  pass_or_fail(check, times.at(2) - 0.25, 1.0e-14);
  pass_or_fail(check, state - (2.0 + (0.027 - 0.008) / 3.0), 1.0e-14);
  times.clear();
  state = 2.0;
  tensor_fem::step_forward_euler(timed_rhs, 0.2, 0.1, state);
  pass_or_fail_bool(check, times.size() == 1);
  pass_or_fail(check, times.at(0) - 0.2, 1.0e-14);
  pass_or_fail(check, state - 2.004, 1.0e-14);

  // Ratios should approach 2 and 8; lower bounds allow finite-step effects.
  for (bool rk3 : {false, true})
  {
    const double ratio = nonlinear_error(rk3, 20) / nonlinear_error(rk3, 40);
    pass_or_fail_bool(check, ratio > (rk3 ? 7.0 : 1.8));
  }

  // position' = velocity and velocity' = -position give cos(t), -sin(t).
  // The 1e-6 bound accommodates RK3 truncation at dt = 0.025, beyond roundoff.
  Oscillator oscillator;
  auto coupled_rhs = [](double, const Oscillator& value)
  {
    return Oscillator{value.velocity, -value.position};
  };
  for (size_t step = 0; step < 20; ++step)
  {
    tensor_fem::step_ssp_rk3(coupled_rhs, 0.025 * static_cast<double>(step),
                           0.025, oscillator);
  }
  pass_or_fail(check, oscillator.position - std::cos(0.5), 1.0e-6);
  pass_or_fail(check, oscillator.velocity + std::sin(0.5), 1.0e-6);

  // Euler agrees across dense, TT, and block states in the default space.
  auto decay_rhs = [](double, const auto& value)
  {
    auto derivative = value;
    derivative *= -1.0;
    return derivative;
  };
  boba::Vector<tensor_fem::space, double> dense({6});
  dense.fill_with(1.0);
  boba::TensorTrain<2, tensor_fem::space, double> tt({2, 3});
  tt.fill_with(1.0);
  boba::BlockVector<decltype(tt)> blocks(2);
  blocks(0) = tt;
  blocks(1) = tt;
  tensor_fem::step_forward_euler(decay_rhs, 0.0, 0.1, dense);
  tensor_fem::step_forward_euler(decay_rhs, 0.0, 0.1, tt);
  tensor_fem::step_forward_euler(decay_rhs, 0.0, 0.1, blocks);
  auto expected = dense;
  expected.fill_with(0.9);
  pass_or_fail(check, boba::norm_difference_inf(dense, expected), 1.0e-12);
  pass_or_fail(check, boba::norm_difference_inf(boba::flatten(tt.decompress()), expected), 1.0e-12);
  for (size_t block = 0; block < 2; ++block)
  {
    pass_or_fail(check, boba::norm_difference_inf(boba::flatten(blocks(block).decompress()), expected), 1.0e-12);
  }

  // Both linear entry points agree with the callback form for u' = -u + t^2;
  // this checks forwarding and forcing evaluation, separate from analytic tests.
  for (bool rk3 : {false, true})
  {
    double linear = 2.0;
    double callback = linear;
    auto forcing = [](double time) { return time * time; };
    auto rhs = [&](double time, const double& value) { return -value + forcing(time); };
    if (rk3)
    {
      tensor_fem::step_ssp_rk3(-1.0, 1.0, 0.2, 0.1, forcing, linear);
      tensor_fem::step_ssp_rk3(rhs, 0.2, 0.1, callback);
    }
    else
    {
      tensor_fem::step_forward_euler(-1.0, 1.0, 0.2, 0.1, forcing, linear);
      tensor_fem::step_forward_euler(rhs, 0.2, 0.1, callback);
    }
    pass_or_fail(check, linear - callback, 1.0e-14);
  }

  boba::finalize();
  return final_check(check);
}
