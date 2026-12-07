// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection_circle_box.cpp
 * @brief Advection on examples/meshes/circle_box.mesh.
 *
 * The mesh covers the square [-8, 8]^2 with 32 NURBS macro-patches and
 * curved interfaces around a central circular region. The exterior consists
 * of four straight sides. The shared patch driver applies the chosen
 * advection angle and time-modulated boundary condition on this mesh.
 */

#include "../advection_common/patch_advection_driver.hpp"

int main(int argc, char* argv[])
{
  // Use the same function duration and final time for both box meshes.
  patch_advection::Parameters defaults;
  defaults.refinement = 1;
  defaults.end_time = 8.0;
  defaults.function_duration = 4.0;
  return patch_advection::run(argc, argv, {
    "examples/meshes/circle_box.mesh", "example_advection_circle_box",
    "Circle box advection", defaults});
}
