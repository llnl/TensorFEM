// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file test_advection_boundary.cpp
 * @brief Check spatial boundary conditions and exact advection solutions.
 *
 * Uses a unit square to check bump centers, support, time modulation, and
 * exact solutions for several advection directions. Checks that refinement
 * preserves the exterior sides and bump profiles of star_nurbs.mesh,
 * circle_box.mesh, and empty_box.mesh. An L-shaped mesh checks that exact
 * evaluation uses the first boundary intersection on a nonconvex domain.
 * Both bump and wall_source boundary conditions are exercised.
 */

#include "../examples/advection_common/patch_advection.hpp"

#include <cmath>
#include <iostream>

namespace
{
using patch_advection::BoundarySegments;
using advection_common::BoundaryCondition;

void close(double actual, double expected)
{
  boba_always_assert(std::abs(actual - expected) < 1.0e-10,
                     "Boundary condition or exact solution differs from the expected value.");
}

void check_square()
{
  auto mesh = mfem::Mesh::MakeCartesian2D(2, 3, mfem::Element::QUADRILATERAL);
  const BoundarySegments bump(mesh), wall(mesh, BoundaryCondition::wall_source);
  boba_always_assert_equal(bump.segments.size(), size_t{4},
                           "A refined square must have four whole boundary sides.");
  close(bump.spatial_function(0.0, 0.5), 1.0);
  close(bump.spatial_function(0.0, 0.6), std::exp(-25.0 / 18.0));
  close(bump.spatial_function(0.0, 0.1), 0.0);
  close(wall.spatial_function(0.0, 0.1), 1.0);
  // These points are 0.1 time units from the left boundary. At t=0.225,
  // the prescribed time function is evaluated at its maximum, t=0.125.
  close(bump.exact_solution(0.1, 0.5, 0.225, 1.0, 0.0, 0.25), 1.0);
  close(bump.exact_solution(0.1, 0.6, 0.225, 1.0, 0.0, 0.25), std::exp(-25.0 / 18.0));
  close(bump.exact_solution(0.1, 0.1, 0.225, 1.0, 0.0, 0.25), 0.0);
  close(wall.exact_solution(0.1, 0.1, 0.225, 1.0, 0.0, 0.25), 1.0);
  close(bump.exact_solution(0.1, 0.5, 0.05, 1.0, 0.0, 0.25), 0.0);
  close(bump.exact_solution(0.1, 0.5, 0.1, 1.0, 0.0, 0.25), 0.0);
  close(bump.exact_solution(0.1, 0.5, 0.35, 1.0, 0.0, 0.25), 0.0);
  const double diagonal = 1.0 / std::sqrt(2.0);
  close(bump.exact_solution(0.1 * diagonal, 0.5 + 0.1 * diagonal,
                            0.225, diagonal, diagonal, 0.25), 1.0);
  close(bump.exact_solution(0.9, 0.5, 0.225, -1.0, 0.0, 0.25), 1.0);
  close(bump.exact_solution(0.5, 0.1, 0.225, 0.0, 1.0, 0.25), 1.0);
  close(bump.exact_solution(0.5, 0.9, 0.225, 0.0, -1.0, 0.25), 1.0);
}

void check_patch_mesh(const char* filename, size_t sides)
{
  mfem::Mesh mesh(filename, 1, 0, true);
  const BoundarySegments original(mesh);
  boba_always_assert_equal(original.segments.size(), sides,
                           "Interior interfaces must not be counted as exterior sides.");
  mesh.UniformRefinement();
  mesh.UniformRefinement();
  const BoundarySegments refined(mesh);
  boba_always_assert_equal(refined.segments.size(), sides,
                           "Refinement must preserve the whole exterior sides.");
  for (const auto& side : original.segments)
  {
    for (const double coordinate : {0.1, 0.4, 0.5, 0.6, 0.9})
    {
      const double x = side.x0 + coordinate * (side.x1 - side.x0);
      const double y = side.y0 + coordinate * (side.y1 - side.y0);
      const double expected = coordinate < 0.2 || coordinate > 0.8 ? 0.0 :
                              std::abs(coordinate - 0.5) < 1.0e-12 ? 1.0 :
                              std::exp(-25.0 / 18.0);
      close(original.spatial_function(x, y), expected);
      close(refined.spatial_function(x, y), expected);
    }
  }
}

void check_nonconvex_boundary()
{
  // Three unit squares form an L. The point (1.5,0.9) reaches the inner
  // horizontal edge at y=1 first, rather than the outer edge at y=2.
  mfem::Mesh mesh(2, 8, 3, 0, 2);
  for (const auto& point : {std::pair{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0},
                           {0.0, 1.0}, {1.0, 1.0}, {2.0, 1.0},
                           {0.0, 2.0}, {1.0, 2.0}})
  {
    mesh.AddVertex(point.first, point.second);
  }
  mesh.AddQuad(0, 1, 4, 3);
  mesh.AddQuad(1, 2, 5, 4);
  mesh.AddQuad(3, 4, 7, 6);
  mesh.FinalizeQuadMesh(1, 0, true);
  mesh.GenerateBoundaryElements();
  const BoundarySegments boundary(mesh);
  close(boundary.exact_solution(1.5, 0.9, 0.225, 0.0, -1.0, 0.25), 1.0);
}
} // namespace

int main()
{
  boba::init();
  check_square();
  check_patch_mesh("examples/meshes/star_nurbs.mesh", 10);
  check_patch_mesh("examples/meshes/circle_box.mesh", 4);
  check_patch_mesh("examples/meshes/empty_box.mesh", 4);
  check_nonconvex_boundary();
  std::cout << "Boundary condition and exact-solution checks passed.\n";
  boba::finalize();
}
