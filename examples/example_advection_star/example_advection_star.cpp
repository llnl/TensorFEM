// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file example_advection_star.cpp
 * @brief Advection on the five-patch star in examples/meshes/star_nurbs.mesh.
 *
 * The mesh has a nonconvex star-shaped exterior with ten straight sides.
 * Its five NURBS macro-patches have affine geometry and initially contain
 * a 2 x 2 element grid each. The shared patch driver applies the chosen
 * advection angle and time-modulated boundary condition on this mesh.
 */

#include "../advection_common/patch_advection_driver.hpp"

int main(int argc, char* argv[])
{
  return patch_advection::run(argc, argv, {
    "examples/meshes/star_nurbs.mesh", "example_advection_star", "Star advection"});
}
