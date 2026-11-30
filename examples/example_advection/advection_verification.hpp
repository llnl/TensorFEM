// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "advection_explicit.hpp"
#include "advection_implicit.hpp"
#include "advection_input.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

namespace advection_example
{

/** @brief Inputs needed to evaluate and report all enabled scheme results. */
struct VerificationInputs
{
  const Parameters& input;
  mfem::Mesh& mesh;
  mfem::FiniteElementSpace& fes;
  const Train& solution;
  const FullVector& full_solution;
  const Train& implicit_solution;
  double time;
  double a;
  double b;
  double operator_error;
  double tt_compression_seconds;
  const ExplicitRunStats& explicit_run;
  const ImplicitRunStats& implicit_run;
};

/**
 * @brief Check final states against the exact solution and enabled scheme pairs.
 *
 * Also prints the machine-readable run summary and, outside CI, saves the
 * selected final state as an MFEM mesh and grid function.
 */
inline void verify_and_report(const VerificationInputs& run)
{
  const auto& input = run.input;
  auto& mesh = run.mesh;
  auto& fes = run.fes;
  const auto& solution = run.solution;
  const auto& full_solution = run.full_solution;
  const auto& implicit_solution = run.implicit_solution;
  const double time = run.time;
  const double a = run.a;
  const double b = run.b;
  const double operator_error = run.operator_error;
  const double tt_compression_seconds = run.tt_compression_seconds;
  const size_t total_dofs = static_cast<size_t>(fes.GetVSize());
  const size_t steps = run.explicit_run.steps;
  const size_t implicit_steps = run.implicit_run.steps;
  const size_t amen_solve_attempts = run.implicit_run.amen_solve_attempts;
  const size_t amen_retried_steps = run.implicit_run.amen_retried_steps;
  const double explicit_difference = run.explicit_run.final_difference;
  const double max_explicit_difference = run.explicit_run.max_difference;
  const double max_implicit_residual = run.implicit_run.max_relative_residual;
  const double tt_runtime_seconds = run.explicit_run.tt_runtime_seconds;
  const double full_runtime_seconds = run.explicit_run.full_runtime_seconds;
  const double implicit_runtime_seconds = run.implicit_run.runtime_seconds;

  //
  // Verification
  //
  FullVector explicit_tt_vector({total_dofs});
  FullVector implicit_tt_vector({total_dofs});
  if (input.explicit_tt)
  {
    explicit_tt_vector = boba::flatten(solution.decompress());
  }
  if (input.implicit_tt)
  {
    implicit_tt_vector = boba::flatten(implicit_solution.decompress());
  }
  const FullVector& final_vector = input.explicit_tt ? explicit_tt_vector :
                                   input.explicit_full ? full_solution : implicit_tt_vector;
  auto grid_function = tensor_fem::make_gf_2d(mesh, fes, final_vector, input.order);
  mfem::FunctionCoefficient exact_coefficient([=](const mfem::Vector& point)
  {
    return exact_solution(point(0), point(1), time, a, b,
                          input.pulse_duration);
  });
  const mfem::IntegrationRule* integration_rules[mfem::Geometry::NumGeom] = {};
  integration_rules[mfem::Geometry::SQUARE] =
    &mfem::IntRules.Get(mfem::Geometry::SQUARE, 40);

  const double l2_error = grid_function.ComputeL2Error(exact_coefficient, integration_rules);
  double full_l2_error = 0.0;
  double implicit_l2_error = 0.0;
  if (input.explicit_full)
  {
    auto full_grid_function = tensor_fem::make_gf_2d(
      mesh, fes, full_solution, input.order);
    full_l2_error = full_grid_function.ComputeL2Error(
      exact_coefficient, integration_rules);
  }
  if (input.implicit_tt)
  {
    auto implicit_grid_function = tensor_fem::make_gf_2d(
      mesh, fes, implicit_tt_vector, input.order);
    implicit_l2_error = implicit_grid_function.ComputeL2Error(
      exact_coefficient, integration_rules);
  }
  const double exact_l2_norm = mfem::ComputeLpNorm(2.0, exact_coefficient, mesh,
                                                   integration_rules);
  const double relative_l2_error = exact_l2_norm > 0.0 ?
                                   l2_error / exact_l2_norm :
                                   std::numeric_limits<double>::quiet_NaN();

  boba_always_assert(std::isfinite(l2_error) && std::isfinite(exact_l2_norm),
                     "The exact-solution error and norm must be finite.");
  if (input.explicit_full)
  {
    boba_always_assert(std::isfinite(full_l2_error),
                       "The full-solution L2 error must be finite.");
  }
  if (input.implicit_tt)
  {
    boba_always_assert(std::isfinite(implicit_l2_error),
                       "The implicit-solution L2 error must be finite.");
  }
  if (input.max_l2_error > 0.0)
  {
    boba_always_assert(l2_error <= input.max_l2_error,
                       "L2 error exceeds the requested verification limit.");
    if (input.explicit_full)
    {
      boba_always_assert(full_l2_error <= input.max_l2_error,
                         "Full-solution L2 error exceeds the requested limit.");
    }
    if (input.implicit_tt)
    {
      boba_always_assert(implicit_l2_error <= input.max_l2_error,
                         "Implicit-solution L2 error exceeds the requested limit.");
    }
  }
  double explicit_tt_implicit_difference = 0.0;
  double explicit_full_implicit_difference = 0.0;
  if (input.explicit_tt && input.implicit_tt)
  {
    explicit_tt_implicit_difference = boba::norm_difference_inf(
      explicit_tt_vector, implicit_tt_vector);
    boba_always_assert(std::isfinite(explicit_tt_implicit_difference) &&
                       explicit_tt_implicit_difference <= input.max_implicit_difference,
                       "Explicit TT and implicit TT solutions differ beyond the requested limit.");
  }
  if (input.explicit_full && input.implicit_tt)
  {
    explicit_full_implicit_difference = boba::norm_difference_inf(
      full_solution, implicit_tt_vector);
    boba_always_assert(std::isfinite(explicit_full_implicit_difference) &&
                       explicit_full_implicit_difference <= input.max_implicit_difference,
                       "Explicit full and implicit TT solutions differ beyond the requested limit.");
  }
  if constexpr (not tensor_fem::is_tensorfem_ci())
  {
    std::ofstream mesh_file("example_advection.mesh");
    boba_always_assert(mesh_file.good(), "Cannot open example_advection.mesh.");
    mesh.Print(mesh_file);
    grid_function.Save("example_advection.gf");
  }

  const double final_norm = boba::norm_frobenius(final_vector);
  boba_always_assert(std::isfinite(final_norm),
                     "Expected a finite solution driven by inflow.");
  if (input.visualize)
  {
    if constexpr (tensor_fem::is_tensorfem_ci())
    {
      std::cerr << "GLVis visualization is disabled in this CI build.\n";
    }
    else
    {
      mfem::socketstream visualization_socket;
      visualization_socket.open("localhost", 19916);
      if (visualization_socket.good())
      {
        tensor_fem::glvis_visualize(mesh, grid_function, visualization_socket,
                                   "Advection final solution");
      }
      else
      {
        std::cerr << "Could not connect to GLVis on localhost:19916. Start"
                  << " `glvis` on this host before using --visualize. The solution"
                  << " was saved to example_advection.mesh and"
                  << " example_advection.gf.\n";
      }
    }
  }
  const size_t reported_steps =
    (input.explicit_tt || input.explicit_full) ? steps : implicit_steps;
  std::cout << std::setprecision(12)
            << "explicit_tt=" << input.explicit_tt
            << " explicit_full=" << input.explicit_full
            << " implicit_tt=" << input.implicit_tt
            << " theta=" << input.theta << " a=" << a << " b=" << b
            << " steps=" << reported_steps << " time=" << time
            << " pulse_duration=" << input.pulse_duration;
  if (input.explicit_tt || input.implicit_tt)
  {
    std::cout << " operator_error=" << operator_error;
  }
  if (input.explicit_tt && input.explicit_full)
  {
    std::cout << " scheme_difference=" << explicit_difference
              << " max_scheme_difference=" << max_explicit_difference;
  }
  if (input.explicit_tt)
  {
    std::cout << " tt_l2_error=" << l2_error;
  }
  if (input.explicit_full)
  {
    std::cout << " full_l2_error=" << full_l2_error;
  }
  if (input.implicit_tt)
  {
    std::cout << " implicit_method=" << input.implicit_method
              << " implicit_cfl=" << input.implicit_cfl
              << " implicit_substeps=" << input.implicit_substeps
              << " implicit_steps=" << implicit_steps
              << " implicit_l2_error=" << implicit_l2_error
              << " max_implicit_residual=" << max_implicit_residual
              << " amen_solve_attempts=" << amen_solve_attempts
              << " amen_retried_steps=" << amen_retried_steps
              << " implicit_runtime_seconds=" << implicit_runtime_seconds;
  }
  if (input.explicit_tt && input.implicit_tt)
  {
    std::cout << " explicit_tt_implicit_difference=" << explicit_tt_implicit_difference;
  }
  if (input.explicit_full && input.implicit_tt)
  {
    std::cout << " explicit_full_implicit_difference=" << explicit_full_implicit_difference;
  }
  if (input.explicit_tt || input.implicit_tt)
  {
    std::cout << " tt_compression_seconds=" << tt_compression_seconds;
  }
  if (input.explicit_tt)
  {
    std::cout << " tt_runtime_seconds=" << tt_runtime_seconds;
  }
  if (input.explicit_full)
  {
    std::cout << " full_runtime_seconds=" << full_runtime_seconds;
  }
  std::cout
            << " solution_norm=" << final_norm
            << " l2_error=" << l2_error
            << " relative_l2_error=" << relative_l2_error << '\n';
  if constexpr (not tensor_fem::is_tensorfem_ci())
  {
    std::cout << "Wrote example_advection.mesh and example_advection.gf\n";
  }
}

} // namespace advection_example
