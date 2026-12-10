# Circle box mesh advection

This example solves advection on `examples/meshes/circle_box.mesh` with
constant coefficients `(cos(theta), sin(theta))` and a zero initial condition.
A centered, time-modulated bump is prescribed on boundary faces where the
coefficient vector has a negative dot product with the outward normal.
The remaining boundary faces use the computed solution.
The angle is measured counterclockwise from the positive x axis, in radians.

Build and run from the repository root:

```sh
make example_advection_circle_box
./example_advection_circle_box_cpu.out --theta 0.7853981633974483
./example_advection_circle_box_cpu.out --theta 0 --explicit_tt --explicit_full
./example_advection_circle_box_cpu.out --bc_type wall_source --theta 0
./example_advection_circle_box_cpu.out --theta 0.7853981633974483 --refinement 2 --explicit_tt --explicit_full
```

The box spans `[-8, 8]^2` and contains 32 NURBS macro-patches, with curved
interfaces around its circular region. DG matrix entries couple these
interfaces, including those marked as boundary elements in the mesh file.
Prescribed values apply only on the exterior square. The exact solution follows
the line in direction `(-cos(theta), -sin(theta))` to that boundary and
evaluates the spatial bump at that intersection and the time function at the
corresponding earlier time.

`--bc_type bump` is the default. It uses the same smooth bump as the Cartesian
advection example, centered on each selected exterior side. The side coordinate
runs from zero to one; the bump is centered at 0.5 with support radius 0.3.
On this box, horizontal sides have their bump centered at `x=0` and vertical
sides at `y=0`. The bump is defined on each whole side, independent of patch
subdivisions and refinement. `--bc_type wall_source` uses a spatial factor
of one along the selected sides. Both choices use the same time modulation.

Defaults are `--refinement 1`, `--order 1`, `--theta pi/4`, `--end_time 8`,
and `--function_duration 4`. The prescribed time function is zero outside its
duration and equals one halfway through it. Increase `--end_time` to evaluate
advection farther across the mesh, or `--refinement` for finer resolution.
At refinement level `r` and order `p`, each patch has `[2^r (p+1)]^2 DG DOFs.
The time step accounts for the smallest sampled Jacobian scale as well as
element edges, so curved and skewed elements can restrict the CFL step.

With no scheme flags, the example runs full-vector and block tensor-train
explicit SSP RK3, plus implicit block tensor-train SDIRK2 with checked AMEn
solves. Use `--explicit_tt`, `--explicit_full`, and `--implicit_tt` to select
schemes. `--implicit_method` also accepts `midpoint` and `backward_euler`.
All solver and error-limit options are shared with the
[star example](../example_advection_star/README.md).

Every run checks the block operator against an independent MFEM sparse update.
The explicit pair is compared after every step. `--max_l2_error` bounds the
absolute L2 error of every enabled scheme, and `--max_implicit_difference`
bounds the final implicit versus explicit difference. L2 errors depend on the
box area, refinement, order, angle, and function duration.

Normal runs save `example_advection_circle_box.mesh` and
`example_advection_circle_box.gf`. To view the final solution:

```sh
glvis -m example_advection_circle_box.mesh -g example_advection_circle_box.gf
```

Start `glvis` and pass `--visualize` to watch time stepping; use
`--visualize_every N` to update every Nth step. The initial state is skipped,
and the final state is always shown. CI builds suppress file output
and visualization so concurrent cases do not collide.

The star, circle box, and [empty box](../example_advection_empty_box/README.md)
drivers only select a mesh, output names, and defaults.
Shared code in `examples/advection_common/` provides patch layout and vector
conversion, sparse block assembly and compression, options, time loops,
boundary evaluation, verification, and GLVis output. The Cartesian
example also reuses `boundary_functions.hpp`. Assembly, inverse DG mass, sparse TT
compression, SSP RK3, and checked AMEn solvers use the TensorFEM helpers.

CI covers both boundary-condition types, all eight compass directions,
refinement, polynomial orders 0–2, and implicit schemes. Every case bounds
the exact-solution L2 error; cases with both explicit schemes also compare
the block tensor train with the full discretization after every step.
At the default angle and final time, the bump's explicit L2 error decreases
from about 1.15 at refinement 1 to 0.70 at refinement 2.
The diagonal SDIRK2 and longer midpoint CI cases use `--amen_tolerance 0.001`
and `--max_implicit_residual 0.001` to keep accumulated solve error within their
`0.01` implicit/full comparison limit. SDIRK2 reconstructs its first increment
from the solved stage, so the stage solve error also contributes to the second
stage's load. The default `0.01` solve tolerance is too loose for the diagonal
case's tighter final comparison.
