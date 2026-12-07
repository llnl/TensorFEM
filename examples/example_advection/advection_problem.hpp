// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "../common.hpp"
#include "../advection_common/boundary_functions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace advection_example
{

inline constexpr boba::execution_space space = boba::default_execution_space;
inline constexpr double radius = advection_common::bump_radius;
inline constexpr double relative_tolerance = 1.0e-12;
inline constexpr double absolute_tolerance = 1.0e-14;

using Train = boba::TensorTrain<2, space, double>;
using TrainMatrix = boba::TensorTrainMatrix<2, space, double>;
using FullVector = boba::Vector<space, double>;
using FullMatrix = boba::Matrix<space, double>;

/** @brief Smooth compact bump centered at 0.5, with support radius 0.3. */
inline double bump(double s)
{
  return advection_common::boundary_bump(s);
}

using advection_common::boundary_time_function;

/**
 * @brief Follow a line to the first selected boundary and evaluate its boundary function.
 *
 * If the boundary intersection requires a time before zero, use the zero
 * initial condition. Otherwise evaluate the coordinate function at that
 * intersection and the time function at the corresponding earlier time.
 */
inline double exact_solution(double x, double y, double time, double a, double b,
                             double function_duration)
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
  const double function_value = boundary_time_function(time - boundary_time, function_duration);
  return function_value * (time_to_x_boundary <= time_to_y_boundary ?
                      bump(y - b * boundary_time) :
                      bump(x - a * boundary_time));
}

} // namespace advection_example
