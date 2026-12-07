// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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
