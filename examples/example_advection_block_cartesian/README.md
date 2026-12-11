# Block Cartesian mesh advection

This example solves constant-velocity DG advection on
`examples/meshes/block_cartesian.mesh`. The square `[0, 7]^2` consists of 49
unit NURBS patches. Each patch supplies one tensor block, and off-diagonal
operator blocks carry upwind fluxes across patch interfaces.

The initial solution is zero. A smooth spatial bump, centered on each whole
inflow side, is multiplied by a smooth time function of duration 2. The
velocity is `(cos(theta), sin(theta))`; the default angle is `pi/4`. The exact
solution follows the characteristic back to an exterior inflow side and
evaluates the prescribed value at the corresponding earlier time. Interior
patch interfaces use the computed solution rather than prescribed values.

Build and run from the TensorFEM repository root:

```sh
make example_advection_block_cartesian
./example_advection_block_cartesian_cpu.out --explicit_tt --explicit_full
./example_advection_block_cartesian_cpu.out --theta 0 --explicit_tt --explicit_full
```

Defaults are `--refinement 1`, `--order 1`, `--end_time 3.5`, and
`--function_duration 2`. Refinement `r` gives `2^r` elements per direction
inside each unit patch. Both explicit schemes use SSP RK3 at the same CFL
step. The shared driver checks the complete block operator against an
independent MFEM sparse update and compares the block TT and full solutions
after every step. `--max_l2_error` bounds the exact-solution L2 error of every
enabled scheme and makes a failed accuracy check return a nonzero exit status.

## Convergence

Run the small refinement sweep with:

```sh
python3 examples/example_advection_block_cartesian/run_convergence.py
```

The script runs both explicit schemes at refinement levels 1, 2, and 3. It
prints their L2 errors and rates and requires each rate to exceed 1. For
successive refinement levels, the rate is `log2(error_coarse / error_fine)`.
Order-one DG is expected to approach second-order spatial convergence once
the boundary bump is resolved; SSP RK3's time error is third order as its CFL
step decreases with the element width.

Measured diagonal-flow errors for both schemes are:

| Refinement | L2 error | Observed rate |
| --- | --- | --- |
| 1 | 0.3978 | — |
| 2 | 0.1876 | 1.085 |
| 3 | 0.05232 | 1.842 |

For a finer study with a stronger rate check:

```sh
python3 examples/example_advection_block_cartesian/run_convergence.py \
  --refinements 2 3 4 --min-rate 1.7
```

The four `ci.yaml` cases check the three diagonal refinement levels with
decreasing L2 limits and cardinal flow at refinement 1. All four compare
block TT and full solutions. Shared implicit solver, boundary-condition, and
visualization options remain available; see the
[star example](../example_advection_star/README.md).

Normal builds save `example_advection_block_cartesian.mesh` and
`example_advection_block_cartesian.gf`. CI builds suppress file output and
visualization so cases can run concurrently. Assembly, tensor/FE mapping,
time stepping, and verification reuse `examples/advection_common/`.
