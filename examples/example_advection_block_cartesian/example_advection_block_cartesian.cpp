// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection_block_cartesian.cpp
 * @brief Constant-velocity DG advection on the 49-patch square [0, 7]^2.
 *
 * Each unit NURBS patch supplies one tensor block. The shared driver assembles
 * the coupled block operator, compares it with an independent MFEM update,
 * and checks the solution against characteristic transport of smooth inflow.
 */

#include "../advection_common/patch_advection_driver.hpp"

/** @brief Run block advection with optional solver, refinement, and error limits. */
int main(int argc, char* argv[])
{
  patch_advection::Parameters defaults;
  defaults.refinement = 1;
  defaults.end_time = 3.5;
  defaults.function_duration = 2.0;
  return patch_advection::run(argc, argv, {
    "examples/meshes/block_cartesian.mesh", "example_advection_block_cartesian",
    "Block Cartesian advection", defaults});
}
