// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "star_advection_operators.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace star_advection
{
/** Diagnostics for the implicit block tensor-train time loop. */
struct ImplicitRunStats
{
  size_t steps = 0;
  size_t solve_attempts = 0;
  size_t retried_steps = 0;
  double max_relative_residual = 0.0;
  double runtime_seconds = 0.0;
};

/** Advance the coupled block system and observe each accepted time step. */
template<class Pulse, class Observer>
ImplicitRunStats run_implicit(const BlockOperator& spatial,
                              const PatchLayout& layout,
                              const BlockTrain& source,
                              BlockTrain& state,
                              tensor_fem::CheckedAMEnBlockSolver& solver,
                              tensor_fem::LinearImplicitMethod method,
                              double end_time, double max_dt, Pulse&& pulse,
                              Observer&& observe)
{
  ImplicitRunStats stats;
  double time = 0.0;
  const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
  while (time < end_time)
  {
    const double remaining = end_time - time;
    const double dt = std::min(max_dt, remaining);
    const auto start = std::chrono::steady_clock::now();
    const double stage_scale = method == tensor_fem::LinearImplicitMethod::sdirk2 ?
                               gamma * dt :
                               method == tensor_fem::LinearImplicitMethod::midpoint ?
                               0.5 * dt : dt;
    auto lhs = make_stage_operator(spatial, layout, stage_scale);
    bool retried = false;
    auto solve_stage = [&](BlockTrain rhs, const BlockTrain* guess)
    {
      tensor_fem::AMEnSolveDiagnostics diagnostics;
      auto answer = solver.solve(lhs.blocks, lhs.mask, std::move(rhs), guess,
                                 diagnostics);
      stats.solve_attempts += diagnostics.attempts;
      stats.max_relative_residual = std::max(stats.max_relative_residual,
                                              diagnostics.relative_residual);
      retried = retried || diagnostics.retried;
      return answer;
    };
    auto forcing_at = [&](double source_time)
    {
      return source * pulse(source_time);
    };
    const BlockTrain* first_guess = stats.steps == 0 ? nullptr : &state;
    if (method == tensor_fem::LinearImplicitMethod::sdirk2)
    {
      auto forcing_one = forcing_at(time + gamma * dt);
      auto rhs_one = state + forcing_one * (gamma * dt);
      auto stage_one = solve_stage(std::move(rhs_one), first_guess);
      auto update = spatial * stage_one;
      update += forcing_one;
      update *= (1.0 - gamma) * dt;
      auto rhs_two = state + update;
      rhs_two += forcing_at(time + dt) * (gamma * dt);
      state = solve_stage(std::move(rhs_two), &stage_one);
    }
    else
    {
      auto rhs = state;
      if (method == tensor_fem::LinearImplicitMethod::midpoint)
      {
        auto update = spatial * state;
        update *= 0.5 * dt;
        rhs += update;
      }
      const double forcing_time = method ==
        tensor_fem::LinearImplicitMethod::midpoint ? time + 0.5 * dt : time + dt;
      rhs += forcing_at(forcing_time) * dt;
      state = solve_stage(std::move(rhs), first_guess);
    }
    if (retried) { ++stats.retried_steps; }
    stats.runtime_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
    time = remaining <= max_dt ? end_time : time + dt;
    ++stats.steps;
    observe(time, stats.steps, state);
  }
  return stats;
}

/** The same smooth pulse shape used by the Cartesian advection example. */
inline double time_pulse(double time, double duration)
{
  if (time <= 0.0 || time >= duration) { return 0.0; }
  const double phase = time / duration;
  return std::exp(4.0 - 1.0 / (phase * (1.0 - phase)));
}

/** Line segments of the physical outer boundary, used for characteristics. */
struct BoundarySegments
{
  struct Segment { double x0, y0, x1, y1; };
  std::vector<Segment> segments;

  explicit BoundarySegments(const mfem::Mesh& mesh)
  {
    for (int edge = 0; edge < mesh.GetNBE(); ++edge)
    {
      mfem::Array<int> vertices;
      mesh.GetBdrElementVertices(edge, vertices);
      boba_always_assert_equal(vertices.Size(), 2,
                               "The star boundary must have straight edges.");
      const double* first = mesh.GetVertex(vertices[0]);
      const double* second = mesh.GetVertex(vertices[1]);
      segments.push_back({first[0], first[1], second[0], second[1]});
    }
  }

  /** Evaluate the uniform wall pulse at the backward characteristic's entry time. */
  double exact_solution(double x, double y, double time, double a, double b,
                        double duration) const
  {
    const double rx = -a, ry = -b;
    double travel = std::numeric_limits<double>::infinity();
    for (const auto& segment : segments)
    {
      const double sx = segment.x1 - segment.x0;
      const double sy = segment.y1 - segment.y0;
      const double denominator = rx * sy - ry * sx;
      if (std::abs(denominator) < 1.0e-12) { continue; }
      const double qx = segment.x0 - x;
      const double qy = segment.y0 - y;
      const double distance = (qx * sy - qy * sx) / denominator;
      const double fraction = (qx * ry - qy * rx) / denominator;
      if (distance > 1.0e-12 && distance < travel &&
          fraction >= -1.0e-10 && fraction <= 1.0 + 1.0e-10)
      {
        travel = distance;
      }
    }
    if (travel > time) { return 0.0; }
    return time_pulse(time - travel, duration);
  }
};

} // namespace star_advection
