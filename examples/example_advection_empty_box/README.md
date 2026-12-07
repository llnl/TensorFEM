# Empty box mesh advection

This example solves advection with the same smooth prescribed boundary conditions as the
[circle box](../example_advection_circle_box/README.md) and
[star](../example_advection_star/README.md) examples, using
`examples/meshes/empty_box.mesh`. The initial condition is zero, and the
advection coefficients are `(cos(theta), sin(theta))`. The angle is measured
counterclockwise from the positive x axis, in radians. Prescribed values apply
on exterior faces where the coefficient vector has a negative dot product
with the outward normal; other faces use the computed solution.

`--bc_type bump` is the default: the Cartesian advection example's centered
spatial bump, multiplied by the common time function. Each selected exterior
side is parameterized from zero to one, with bump center 0.5 and support radius
0.3. On this box the centers are `x=0` on horizontal sides and `y=0` on
vertical sides. Patch subdivisions and refinement do not change the bump.
`--bc_type wall_source` uses a spatial factor of one along the selected sides,
with the same time modulation.

Build and run from the repository root:

```sh
make example_advection_empty_box
./example_advection_empty_box_cpu.out --theta 0.7853981633974483
./example_advection_empty_box_cpu.out --theta 0 --explicit_tt --explicit_full
./example_advection_empty_box_cpu.out --bc_type wall_source --theta 0
```

The mesh covers `[-8, 8]^2` with 16 NURBS macro-patches and straight interfaces.
DG matrix entries couple marked interior interfaces. Prescribed boundary conditions
apply only on the exterior square. The shared exact-solution check follows
the line in direction `(-cos(theta), -sin(theta))` to that boundary.

Defaults match the circle box example: `--refinement 1`, `--order 1`,
`--theta pi/4`, `--end_time 8`, and `--function_duration 4`. At refinement `r`
and order `p`, each patch has `[2^r (p+1)]^2` DG degrees of freedom.
Increase `--refinement` for finer resolution:

```sh
./example_advection_empty_box_cpu.out --theta 0.7853981633974483 --refinement 2 --explicit_tt --explicit_full
```

With no scheme flags, full-vector and block TT explicit SSP RK3 and implicit
block TT SDIRK2 all run. Use `--explicit_tt`, `--explicit_full`, and
`--implicit_tt` to select schemes. Solver options, numerical acceptance
limits, and visualization controls are shared with the other patch examples;
see the [star documentation](../example_advection_star/README.md).

Normal runs save `example_advection_empty_box.mesh` and
`example_advection_empty_box.gf`. To view the final solution:

```sh
glvis -m example_advection_empty_box.mesh -g example_advection_empty_box.gf
```

Start `glvis` and add `--visualize` to watch time stepping. The initial state
is skipped; `--visualize_every N` selects every Nth step, and the final state
is always shown. CI builds suppress
visualization and file output so cases can run concurrently.

The entry point only selects mesh and output names and defaults. Patch layout,
operators, time stepping, boundary evaluation, error checks, and GLVis
output all use the existing `examples/advection_common/` implementation.

The 16 cases in `ci.yaml` cover both boundary-condition types, all eight compass directions, a negative angle,
refinement, orders 0 and 2, backward Euler, and midpoint after the prescribed
time function becomes zero.
Each case checks an absolute L2 error limit; enabled schemes are compared using
the shared acceptance checks. At the default diagonal angle and final time,
the bump's explicit L2 error decreases from about 1.37 at refinement 1 to 1.01
at refinement 2. Matching time and boundary-function defaults makes comparisons with the
circle box example straightforward, while the number and size of patches differ.
