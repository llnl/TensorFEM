// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../advection_common/patch_advection_driver.hpp"

int main(int argc, char* argv[])
{
  return patch_advection::run(argc, argv, {
    "examples/meshes/star_nurbs.mesh", "example_advection_star", "Star advection"});
}
