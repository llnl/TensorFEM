// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "../common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace advection_example
{

inline constexpr boba::execution_space space = boba::default_execution_space;
inline constexpr double radius = 0.3;
inline constexpr double relative_tolerance = 1.0e-12;
inline constexpr double absolute_tolerance = 1.0e-14;

using Train = boba::TensorTrain<2, space, double>;
using TrainMatrix = boba::TensorTrainMatrix<2, space, double>;
using FullVector = boba::Vector<space, double>;
using FullMatrix = boba::Matrix<space, double>;

/** @brief Smooth compact bump centered at 0.5, with support radius 0.3. */
inline double bump(double s)
{
  const double distance = s - 0.5;
  constexpr double radius_squared = radius * radius;
  if (std::abs(distance) >= radius)
  {
    return 0.0;
  }
  return std::exp(1.0 / radius_squared -
                  1.0 / (radius_squared - distance * distance));
}

/** @brief Smooth inflow pulse that vanishes outside (0, duration). */
inline double time_pulse(double time, double duration)
{
  if (time <= 0.0 || time >= duration)
  {
    return 0.0;
  }
  const double phase = time / duration;
  return std::exp(4.0 - 1.0 / (phase * (1.0 - phase)));
}

/**
 * @brief Trace backward to the first inflow boundary and evaluate its data.
 *
 * If the characteristic has not reached a boundary by time, the initial
 * value is zero. Otherwise the bump is evaluated at the boundary arrival
 * point and the pulse at the corresponding entry time.
 */
inline double exact_solution(double x, double y, double time, double a, double b,
                             double pulse_duration)
{
  const double infinity = std::numeric_limits<double>::infinity();
  const double time_to_x_boundary = a > 0.0 ? x / a :
                                    a < 0.0 ? (1.0 - x) / -a : infinity;
  const double time_to_y_boundary = b > 0.0 ? y / b :
                                    b < 0.0 ? (1.0 - y) / -b : infinity;
  const double boundary_time = std::min(time_to_x_boundary, time_to_y_boundary);
  if (boundary_time > time)
  {
    return 0.0;
  }
  const double amplitude = time_pulse(time - boundary_time, pulse_duration);
  return amplitude * (time_to_x_boundary <= time_to_y_boundary ?
                      bump(y - b * boundary_time) :
                      bump(x - a * boundary_time));
}

} // namespace advection_example
