// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "patch_advection_operators.hpp"
#include "boundary_functions.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace patch_advection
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
template<class TimeFunction, class Observer>
ImplicitRunStats run_implicit(const BlockOperator& spatial,
                              const PatchLayout& layout,
                              const BlockTrain& source,
                              BlockTrain& state,
                              tensor_fem::CheckedAMEnBlockSolver& solver,
                              tensor_fem::LinearImplicitMethod method,
                              double end_time, double max_dt,
                              TimeFunction&& time_function,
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
    auto function_at = [&](double source_time)
    {
      return source * time_function(source_time);
    };
    const BlockTrain* first_guess = stats.steps == 0 ? nullptr : &state;
    if (method == tensor_fem::LinearImplicitMethod::sdirk2)
    {
      auto function_one = function_at(time + gamma * dt);
      auto rhs_one = state + function_one * (gamma * dt);
      auto stage_one = solve_stage(std::move(rhs_one), first_guess);
      auto update = spatial * stage_one;
      update += function_one;
      update *= (1.0 - gamma) * dt;
      auto rhs_two = state + update;
      rhs_two += function_at(time + dt) * (gamma * dt);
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
      const double function_time = method ==
        tensor_fem::LinearImplicitMethod::midpoint ? time + 0.5 * dt : time + dt;
      rhs += function_at(function_time) * dt;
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

using advection_common::boundary_time_function;

/** Whole straight exterior sides, used for assembly and exact evaluation. */
struct BoundarySegments
{
  struct Segment { double x0, y0, x1, y1; };
  std::vector<Segment> segments;
  advection_common::BoundaryCondition type;

  explicit BoundarySegments(const mfem::Mesh& mesh,
    advection_common::BoundaryCondition condition = advection_common::BoundaryCondition::bump)
    : type(condition)
  {
    for (int edge = 0; edge < mesh.GetNBE(); ++edge)
    {
      // Mesh files may also mark interior interfaces as boundary elements.
      // Match MFEM's DG boundary integrators: only exterior faces use
      // prescribed values.
      int first_element, second_element;
      mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(edge),
                           &first_element, &second_element);
      if (second_element >= 0) { continue; }
      mfem::Array<int> vertices;
      mesh.GetBdrElementVertices(edge, vertices);
      boba_always_assert_equal(vertices.Size(), 2,
                               "The boundary must have straight edges.");
      const double* first = mesh.GetVertex(vertices[0]);
      const double* second = mesh.GetVertex(vertices[1]);
      segments.push_back({first[0], first[1], second[0], second[1]});
    }
    boba_always_assert(!segments.empty(), "The mesh has no exterior boundary.");
    // Join adjacent collinear pieces so the bump is centered on a whole side,
    // rather than repeated on each element or macro-patch boundary piece.
    for (size_t i = 0; i < segments.size(); ++i)
    {
      bool merged = true;
      while (merged)
      {
        merged = false;
        for (size_t j = i + 1; j < segments.size() && !merged; ++j)
        {
          const auto first = segments[i], second = segments[j];
          for (int k = 0; k < 2 && !merged; ++k)
          {
            const double cx = k == 0 ? first.x0 : first.x1;
            const double cy = k == 0 ? first.y0 : first.y1;
            const double ax = k == 0 ? first.x1 : first.x0;
            const double ay = k == 0 ? first.y1 : first.y0;
            for (int l = 0; l < 2 && !merged; ++l)
            {
              const double dx = l == 0 ? second.x0 : second.x1;
              const double dy = l == 0 ? second.y0 : second.y1;
              const double bx = l == 0 ? second.x1 : second.x0;
              const double by = l == 0 ? second.y1 : second.y0;
              const double length_a = std::hypot(ax - cx, ay - cy);
              const double length_b = std::hypot(bx - dx, by - dy);
              const double cross = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx);
              const double dot = (ax - cx) * (bx - cx) + (ay - cy) * (by - cy);
              if (std::hypot(cx - dx, cy - dy) <= 1.0e-10 * (length_a + length_b) &&
                  std::abs(cross) <= 1.0e-10 * length_a * length_b && dot < 0.0)
              {
                segments[i] = {ax, ay, bx, by};
                segments.erase(segments.begin() + static_cast<std::ptrdiff_t>(j));
                merged = true;
              }
            }
          }
        }
      }
    }
  }

  /** Evaluate the spatial factor on the closest exterior side. */
  double spatial_function(double x, double y) const
  {
    double nearest = std::numeric_limits<double>::infinity();
    double coordinate = 0.0;
    for (const auto& segment : segments)
    {
      const double sx = segment.x1 - segment.x0;
      const double sy = segment.y1 - segment.y0;
      const double fraction = std::clamp(
        ((x - segment.x0) * sx + (y - segment.y0) * sy) / (sx * sx + sy * sy),
        0.0, 1.0);
      const double distance = std::hypot(x - segment.x0 - fraction * sx,
                                          y - segment.y0 - fraction * sy);
      if (distance < nearest)
      {
        nearest = distance;
        coordinate = fraction;
      }
    }
    return advection_common::boundary_spatial_function(coordinate, type);
  }

  /** Evaluate prescribed values at the earlier time given by a boundary intersection. */
  double exact_solution(double x, double y, double time, double a, double b,
                        double duration) const
  {
    const double rx = -a, ry = -b;
    double boundary_time = std::numeric_limits<double>::infinity();
    double boundary_coordinate = 0.0;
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
      if (distance > 1.0e-12 && distance < boundary_time &&
          fraction >= -1.0e-10 && fraction <= 1.0 + 1.0e-10)
      {
        boundary_time = distance;
        boundary_coordinate = fraction;
      }
    }
    if (boundary_time > time) { return 0.0; }
    return advection_common::boundary_spatial_function(boundary_coordinate, type) *
           boundary_time_function(time - boundary_time, duration);
  }
};

} // namespace patch_advection
