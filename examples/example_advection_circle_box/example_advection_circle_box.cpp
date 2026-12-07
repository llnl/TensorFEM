// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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
