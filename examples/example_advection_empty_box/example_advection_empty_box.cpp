// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection_empty_box.cpp
 * @brief Advection on examples/meshes/empty_box.mesh.
 *
 * The mesh covers the square [-8, 8]^2 with 16 NURBS macro-patches and
 * straight interfaces. It has the same four exterior sides as circle_box.mesh.
 * The shared patch driver applies the chosen advection angle and
 * time-modulated boundary condition on this mesh.
 */

#include "../advection_common/patch_advection_driver.hpp"

int main(int argc, char* argv[])
{
  // Match the circle-box time scales on the same [-8, 8]^2 domain.
  patch_advection::Parameters defaults;
  defaults.refinement = 1;
  defaults.end_time = 8.0;
  defaults.function_duration = 4.0;
  return patch_advection::run(argc, argv, {
    "examples/meshes/empty_box.mesh", "example_advection_empty_box",
    "Empty box advection", defaults});
}
