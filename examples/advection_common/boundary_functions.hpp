// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cmath>

namespace advection_common
{

enum class BoundaryCondition { bump, wall_source };

inline constexpr double bump_radius = 0.3;

/** Centered bump on a boundary side parameterized from zero to one. */
inline double boundary_bump(double coordinate)
{
  const double distance = coordinate - 0.5;
  constexpr double radius_squared = bump_radius * bump_radius;
  if (std::abs(distance) >= bump_radius) { return 0.0; }
  return std::exp(1.0 / radius_squared -
                  1.0 / (radius_squared - distance * distance));
}

/** Spatial factor; both choices use the same prescribed time function. */
inline double boundary_spatial_function(double coordinate, BoundaryCondition type)
{
  return type == BoundaryCondition::wall_source ? 1.0 : boundary_bump(coordinate);
}

/** Smooth prescribed time function, with maximum one, zero outside (0, duration). */
inline double boundary_time_function(double time, double duration)
{
  if (time <= 0.0 || time >= duration) { return 0.0; }
  const double phase = time / duration;
  return std::exp(4.0 - 1.0 / (phase * (1.0 - phase)));
}

} // namespace advection_common
