// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "boba.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <type_traits>
#include <utility>

namespace tensor_fem
{

/** @brief Controls AMEn retries and the independently measured residual guard. */
struct AMEnSolveOptions
{
   double convergence_tolerance;
   double max_relative_residual;
   size_t initial_sweeps;
   size_t max_sweeps;
   size_t kickrank;
   int max_direct_solve_size;
};

/** @brief Diagnostics from one accepted AMEn linear solve. */
struct AMEnSolveDiagnostics
{
   double relative_residual = 0.0;
   size_t attempts = 0;
   bool retried = false;
};

/**
 * @brief Solve a tensor-train linear system with AMEn and a residual guard.
 *
 * Each retry starts from the same initial guess and random state, doubles the
 * sweep budget up to max_sweeps, and accepts only a finite relative residual.
 * The random state advances only when a trial is accepted.
 */
class CheckedAMEnSolver
{
public:
   /** @brief Validate the AMEn settings and initialize a reproducible solver. */
   explicit CheckedAMEnSolver(AMEnSolveOptions options, int random_seed)
      : options_(options), random_(random_seed)
   {
      boba_always_assert(std::isfinite(options_.convergence_tolerance) &&
                         options_.convergence_tolerance > 0.0,
                         "AMEn convergence tolerance must be finite and positive.");
      boba_always_assert(std::isfinite(options_.max_relative_residual) &&
                         options_.max_relative_residual > 0.0,
                         "AMEn residual limit must be finite and positive.");
      boba_always_assert(options_.initial_sweeps > 0 &&
                         options_.initial_sweeps <= options_.max_sweeps,
                         "AMEn initial sweeps must be between 1 and the maximum.");
      boba_always_assert(options_.kickrank > 0 && options_.max_direct_solve_size > 0,
                         "AMEn kickrank and dense solve size must be positive.");
      solver_.convergence_tolerance = options_.convergence_tolerance;
      solver_.max_sweeps = options_.initial_sweeps;
      solver_.kickrank = options_.kickrank;
      solver_.max_direct_solve_size = options_.max_direct_solve_size;
   }

   /**
    * @brief Solve lhs * x = rhs, retrying until the measured residual is accepted.
    *
    * initial_guess may be null, in which case rhs is used. diagnostics reports
    * the accepted residual and all attempts, including failed trials.
    */
   template<class Matrix, class Train>
   Train solve(const Matrix& lhs, Train rhs, const Train* initial_guess,
               AMEnSolveDiagnostics& diagnostics)
   {
      diagnostics = {};
      rhs.svd_tolerance_absolute = 0.0;
      rhs.round();
      const Train& guess = initial_guess == nullptr ? rhs : *initial_guess;
      const double rhs_norm = boba::norm_frobenius(rhs);
      const auto stage_random = random_;
      size_t trial_sweeps = options_.initial_sweeps;
      for (;;)
      {
         solver_.max_sweeps = trial_sweeps;
         auto trial_random = stage_random;
         auto solution = solver_.solve(lhs, rhs, guess, trial_random);
         ++diagnostics.attempts;
         solution.svd_tolerance_absolute = 0.0;
         solution.round();
         const double residual = boba::norm_difference_frobenius(
            boba::flatten((lhs * solution).decompress()),
            boba::flatten(rhs.decompress())) /
            std::max(rhs_norm, 1.0e-14);
         if (std::isfinite(residual) && residual <= options_.max_relative_residual)
         {
            diagnostics.relative_residual = residual;
            random_ = std::move(trial_random);
            return solution;
         }
         if (trial_sweeps == options_.max_sweeps)
         {
            std::cerr << "AMEn residual=" << residual << " rhs_norm=" << rhs_norm
                      << " sweeps=" << trial_sweeps << '\n';
            boba_always_assert(std::isfinite(residual) &&
                               residual <= options_.max_relative_residual,
                               "AMEn failed the relative residual check.");
         }
         diagnostics.retried = true;
         trial_sweeps += std::min(trial_sweeps,
                                  options_.max_sweeps - trial_sweeps);
      }
   }

private:
   AMEnSolveOptions options_;
   boba::TensorTrainAMEN<double> solver_;
   boba::random::RandomContext random_;
};

/** @brief Checked AMEn solve for coupled block tensor-train systems. */
class CheckedAMEnBlockSolver
{
public:
   explicit CheckedAMEnBlockSolver(AMEnSolveOptions options, int random_seed)
      : options_(options), random_(random_seed)
   {
      boba_always_assert(std::isfinite(options_.convergence_tolerance) &&
                         options_.convergence_tolerance > 0.0,
                         "Block AMEn convergence tolerance must be positive.");
      boba_always_assert(std::isfinite(options_.max_relative_residual) &&
                         options_.max_relative_residual > 0.0,
                         "Block AMEn residual limit must be positive.");
      boba_always_assert(options_.initial_sweeps > 0 &&
                         options_.initial_sweeps <= options_.max_sweeps,
                         "Block AMEn sweep limits are invalid.");
      boba_always_assert(options_.kickrank > 0 && options_.max_direct_solve_size > 0,
                         "Block AMEn enrichment and dense limit must be positive.");
      solver_.convergence_tolerance = options_.convergence_tolerance;
      solver_.max_sweeps = options_.initial_sweeps;
      solver_.kickrank = options_.kickrank;
      solver_.max_direct_solve_size = options_.max_direct_solve_size;
   }

   /** Solve a block system, checking the uncompressed global residual. */
   template<class Operator, class BlockTrain>
   BlockTrain solve(const Operator& lhs,
                    const boba::Matrix<boba::host_space, size_t>& mask,
                    BlockTrain rhs, const BlockTrain* initial_guess,
                    AMEnSolveDiagnostics& diagnostics)
   {
      diagnostics = {};
      for (size_t block = 0; block < rhs.block_size; ++block)
      {
         rhs(block).svd_tolerance_absolute = 0.0;
      }
      rhs.round();
      const BlockTrain& guess = initial_guess == nullptr ? rhs : *initial_guess;
      const double rhs_norm = boba::norm_frobenius(rhs);
      const auto stage_random = random_;
      size_t trial_sweeps = options_.initial_sweeps;
      for (;;)
      {
         solver_.max_sweeps = trial_sweeps;
         auto trial_random = stage_random;
         auto host_solution = solver_.solve(lhs, rhs, guess, trial_random);
         BlockTrain solution;
         if constexpr (std::is_same_v<BlockTrain, decltype(host_solution)>)
         {
            solution = std::move(host_solution);
         }
         else
         {
            // BoBa returns host blocks; copy each TT to the caller's space.
            solution = BlockTrain(host_solution.block_size);
            solution.m_name = host_solution.m_name;
            for (size_t block = 0; block < host_solution.block_size; ++block)
            {
               solution(block) = host_solution(block);
            }
         }
         ++diagnostics.attempts;
         for (size_t block = 0; block < solution.block_size; ++block)
         {
            solution(block).svd_tolerance_absolute = 0.0;
         }
         solution.round();
         auto product = boba::apply_masked(lhs, solution, mask);
         double residual_squared = 0.0;
         for (size_t block = 0; block < rhs.block_size; ++block)
         {
            const double block_residual = boba::norm_difference_frobenius(
               boba::flatten(product(block).decompress()),
               boba::flatten(rhs(block).decompress()));
            residual_squared += block_residual * block_residual;
         }
         const double residual = std::sqrt(residual_squared) /
                                 std::max(rhs_norm, 1.0e-14);
         if (std::isfinite(residual) && residual <= options_.max_relative_residual)
         {
            diagnostics.relative_residual = residual;
            random_ = std::move(trial_random);
            return solution;
         }
         if (trial_sweeps == options_.max_sweeps)
         {
            std::cerr << "Block AMEn residual=" << residual
                      << " rhs_norm=" << rhs_norm
                      << " sweeps=" << trial_sweeps << '\n';
            boba_always_assert(std::isfinite(residual) &&
                               residual <= options_.max_relative_residual,
                               "Block AMEn failed the relative residual check.");
         }
         diagnostics.retried = true;
         trial_sweeps += std::min(trial_sweeps,
                                  options_.max_sweeps - trial_sweeps);
      }
   }

private:
   AMEnSolveOptions options_;
   boba::TensorTrainAMENBlock<double> solver_;
   boba::random::RandomContext random_;
};

/** @brief Available implicit methods for a linear system u' = A u + f(t). */
enum class LinearImplicitMethod { backward_euler, midpoint, sdirk2 };

/**
 * @brief Advance a linear tensor-train system by one implicit time step.
 *
 * Advances u' = A u + f(t) using backward Euler, midpoint, or SDIRK2.
 * function_at(t) returns f(t) as a tensor train. solve_stage(lhs, rhs, guess)
 * solves one stage and may collect solver diagnostics; guess may be null.
 * The same left-hand operator is used for both SDIRK2 stages. Its diagonal
 * coefficient is gamma = 1 - 1/sqrt(2), making this second-order method
 * L-stable. The returned state is at time + dt.
 */
template<class Matrix, class Train, class FunctionAt, class SolveStage>
Train step_linear_implicit(const Matrix& spatial_operator,
                           const Matrix& identity,
                           const Train& old_state,
                           double time, double dt,
                           LinearImplicitMethod method,
                           FunctionAt&& function_at,
                           SolveStage&& solve_stage,
                           const Train* first_guess = nullptr)
{
   boba_always_assert(std::isfinite(time) && std::isfinite(dt) && dt > 0.0,
                      "Implicit stage time and step must be finite and positive.");
   boba_always_assert(method == LinearImplicitMethod::backward_euler ||
                      method == LinearImplicitMethod::midpoint ||
                      method == LinearImplicitMethod::sdirk2,
                      "Unknown linear implicit method.");
   const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
   const double operator_dt = method == LinearImplicitMethod::sdirk2 ? gamma * dt :
                              method == LinearImplicitMethod::midpoint ? 0.5 * dt : dt;
   auto lhs = identity - operator_dt * spatial_operator;
   lhs.svd_tolerance_absolute = 0.0;
   lhs.round();

   if (method == LinearImplicitMethod::sdirk2)
   {
      const double first_time = time + gamma * dt;
      auto rhs_one = old_state;
      auto function_one = function_at(first_time);
      auto scaled_function_one = function_one;
      scaled_function_one *= gamma * dt;
      rhs_one += scaled_function_one;
      auto stage_one = solve_stage(lhs, std::move(rhs_one), first_guess);

      auto stage_update = spatial_operator * stage_one;
      stage_update += function_one;
      stage_update.round();
      stage_update *= (1.0 - gamma) * dt;
      auto rhs_two = old_state + stage_update;
      auto function_two = function_at(time + dt);
      function_two *= gamma * dt;
      rhs_two += function_two;
      return solve_stage(lhs, std::move(rhs_two), &stage_one);
   }

   auto rhs = old_state;
   if (method == LinearImplicitMethod::midpoint)
   {
      auto advection_update = spatial_operator * old_state;
      advection_update *= operator_dt;
      rhs += advection_update;
   }
   const double function_time = time +
      (method == LinearImplicitMethod::midpoint ? 0.5 : 1.0) * dt;
   auto function_value = function_at(function_time);
   function_value *= dt;
   rhs += function_value;
   return solve_stage(lhs, std::move(rhs), first_guess);
}

} // namespace tensor_fem
