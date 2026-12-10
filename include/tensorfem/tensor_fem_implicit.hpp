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
   /** @brief Validate block AMEn settings and seed reproducible stage solves. */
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

   /**
    * @brief Solve a block system and accept only a finite uncompressed relative residual.
    *
    * mask supplies host-space block connectivity; rhs is an owned copy.
    * initial_guess may be null to use rhs. diagnostics records all attempts
    * and the accepted residual. The returned blocks use the caller's space,
    * and the solver random state advances only after acceptance.
    */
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

/** @brief Available implicit methods; the original enum name remains supported. */
enum class LinearImplicitMethod { backward_euler, midpoint, sdirk2 };
using ImplicitMethod = LinearImplicitMethod;

namespace detail
{
/**
 * @brief Validate a step and return the method's diagonal stage coefficient.
 *
 * Rejects nonfinite time or dt, nonpositive dt, and unknown methods. Returns
 * dt for backward Euler, dt / 2 for midpoint, or gamma * dt for SDIRK2.
 */
inline double implicit_stage_dt(double time, double dt, ImplicitMethod method)
{
   boba_always_assert(std::isfinite(time) && std::isfinite(dt) && dt > 0.0,
                      "Implicit stage time and step must be finite and positive.");
   boba_always_assert(method == ImplicitMethod::backward_euler ||
                      method == ImplicitMethod::midpoint ||
                      method == ImplicitMethod::sdirk2,
                      "Unknown implicit method.");
   return method == ImplicitMethod::sdirk2 ? (1.0 - 1.0 / std::sqrt(2.0)) * dt :
          method == ImplicitMethod::midpoint ? 0.5 * dt : dt;
}

/** @brief Round an arithmetic update when State supports round(), using its existing tolerances. */
template<class State>
void round_implicit_update(State& state)
{
   if constexpr (requires { state.round(); }) { state.round(); }
}
} // namespace detail

/**
 * @brief Advance u' = rhs(t, u) using a caller-supplied implicit stage solver.
 *
 * solve_stage(base, stage_time, stage_dt, guess) returns an owning State solving
 * stage = base + stage_dt * rhs(stage_time, stage). The optional guess pointer
 * is valid during the callback; SDIRK2 uses its first stage as the second guess.
 * The solver owns convergence checks, solved-stage rounding, and diagnostics.
 *
 * State needs value semantics, operator+=, and scalar operator*=. This supports
 * dense, TT, block TT, and caller-defined coupled states. If round() is present,
 * it controls the intermediate SDIRK2 increment and the final midpoint update.
 * Midpoint solves at time + dt / 2 and returns 2 * stage - old_state. SDIRK2
 * uses gamma = 1 - 1/sqrt(2) and is stiffly accurate and L-stable.
 *
 * Choose stage solve tolerances to control accumulated integration error.
 * In SDIRK2, an inexact first stage contributes its solve defect to the second
 * base through `(stage_one - old_state) * (1 - gamma) / gamma`. A stage residual
 * limit alone does not bound the final solution error by the same tolerance.
 *
 * @code
 * state = tensor_fem::step_implicit(state, time, dt,
 *    tensor_fem::ImplicitMethod::sdirk2, solve_stage);
 * @endcode
 */
template<class State, class SolveStage>
State step_implicit(const State& old_state, double time, double dt,
                    ImplicitMethod method, SolveStage&& solve_stage,
                    const State* first_guess = nullptr)
{
   const double stage_dt = detail::implicit_stage_dt(time, dt, method);
   if (method == ImplicitMethod::backward_euler)
   {
      return solve_stage(old_state, time + dt, stage_dt, first_guess);
   }

   const double first_time = time + stage_dt;
   State stage_one = solve_stage(old_state, first_time, stage_dt, first_guess);
   auto old_update = old_state;
   old_update *= -1.0;
   if (method == ImplicitMethod::midpoint)
   {
      stage_one *= 2.0;
      stage_one += old_update;
      detail::round_implicit_update(stage_one);
      return stage_one;
   }

   auto increment = stage_one;
   increment += old_update;
   detail::round_implicit_update(increment);
   increment *= (dt - stage_dt) / stage_dt;
   auto base_two = old_state;
   base_two += increment;
   return solve_stage(base_two, time + dt, stage_dt, &stage_one);
}

namespace detail
{
/**
 * @brief Adapt shared implicit stages to linear solves with a supplied mass action.
 *
 * apply_mass(base) returns M * base, or a copy for the mass-inverted form.
 * function_at supplies f(t), and solve_stage solves the resulting lhs/rhs pair
 * with an optional initial guess. Builds and rounds M - stage_dt * K once per
 * step; both SDIRK2 stages share it. Returns the state at time + dt.
 */
template<class Matrix, class State, class ApplyMass, class FunctionAt, class SolveStage>
State step_linear_implicit_impl(const Matrix& spatial_operator, const Matrix& mass,
                                const State& old_state, double time, double dt,
                                ImplicitMethod method, ApplyMass&& apply_mass,
                                FunctionAt&& function_at, SolveStage&& solve_stage,
                                const State* first_guess)
{
   const double stage_dt = implicit_stage_dt(time, dt, method);
   auto lhs = mass - stage_dt * spatial_operator;
   if constexpr (requires { lhs.svd_tolerance_absolute = 0.0; })
   {
      lhs.svd_tolerance_absolute = 0.0;
   }
   round_implicit_update(lhs);
   // Form each stage load from its base and forcing; the caller checks the solve.
   auto solve = [&](const State& base, double stage_time, double coefficient,
                    const State* guess)
   {
      State rhs = apply_mass(base);
      State forcing = function_at(stage_time);
      forcing *= coefficient;
      rhs += forcing;
      return solve_stage(lhs, std::move(rhs), guess);
   };
   return step_implicit(old_state, time, dt, method, solve, first_guess);
}
} // namespace detail

/**
 * @brief Advance the mass-inverted linear system u' = A u + f(t).
 *
 * function_at(t) returns f(t) as a State. solve_stage(lhs, rhs, guess) solves
 * lhs * stage = rhs and may collect diagnostics; guess may be null. identity
 * must represent I. Both SDIRK2 stages share I - gamma * dt * A. The returned
 * state is at time + dt. This preserves the original linear entry point.
 */
template<class Matrix, class State, class FunctionAt, class SolveStage>
State step_linear_implicit(const Matrix& spatial_operator, const Matrix& identity,
                           const State& old_state, double time, double dt,
                           LinearImplicitMethod method, FunctionAt&& function_at,
                           SolveStage&& solve_stage, const State* first_guess = nullptr)
{
   auto apply_mass = [](const State& base) { return base; };
   return detail::step_linear_implicit_impl(spatial_operator, identity, old_state,
      time, dt, method, apply_mass, std::forward<FunctionAt>(function_at),
      std::forward<SolveStage>(solve_stage), first_guess);
}

/**
 * @brief Advance M u' = K u + f(t) without explicitly applying M inverse.
 *
 * Forms M - stage_dt * K once per step and M * base + stage_dt * f(stage_time)
 * for each stage. function_at and solve_stage follow step_linear_implicit's
 * interface; dense, TT, and block representations use their own linear solver.
 */
template<class Matrix, class State, class FunctionAt, class SolveStage>
State step_linear_implicit_mass(const Matrix& spatial_operator, const Matrix& mass,
                                const State& old_state, double time, double dt,
                                ImplicitMethod method, FunctionAt&& function_at,
                                SolveStage&& solve_stage,
                                const State* first_guess = nullptr)
{
   auto apply_mass = [&](const State& base) { return mass * base; };
   return detail::step_linear_implicit_impl(spatial_operator, mass, old_state,
      time, dt, method, apply_mass, std::forward<FunctionAt>(function_at),
      std::forward<SolveStage>(solve_stage), first_guess);
}

} // namespace tensor_fem
