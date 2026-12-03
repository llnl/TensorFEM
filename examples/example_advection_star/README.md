# Star mesh advection with a block operator

This example solves constant-velocity advection on the five-patch star in
`examples/meshes/star_nurbs.mesh`:

\[
u_t + (\cos\theta,\sin\theta)\cdot\nabla u = 0, \qquad u(x,y,0)=0.
\]

Every wall has the same prescribed time-modulated pulse, with no spatial
variation along the boundary. For duration $D$ (default 0.25), the pulse is

\[
p(t)=\begin{cases}
\exp\!\left(4-\frac{1}{(t/D)(1-t/D)}\right), & 0<t<D,\\
0, & \text{otherwise}.
\end{cases}
\]

The pulse peaks at one at $t=D/2$. MFEM's upwind DG boundary integrator
applies it where the velocity $(\cos\theta,\sin\theta)$ points **into**
the star. Outflow faces use the interior solution.

The mesh has five NURBS macro-patches, initially with a 2 × 2 element grid in
each patch. The example converts its geometry to a nodal space before DG face
assembly. Each patch becomes one row and column of a `boba::BlockOperator`.
Diagonal blocks transport within a patch; off-diagonal blocks carry DG flux
across patch interfaces. The example applies each element's mass inverse to
only the sparse columns coupled to that element, then compresses nonzero
blocks to two-mode tensor-train matrices. No dense patch matrix is constructed.
A full MFEM sparse update supplies an independent check of the block assembly.

By default, explicit SSP RK3 runs with both a full vector and a block tensor
train, and implicit SDIRK2 runs with block AMEn. The two explicit states are
checked after every step; enabled schemes are compared at the final time.
The exact solution is evaluated by tracing backward to the first intersection
with the star boundary: it is the pulse at the entry time, or zero if the
characteristic has not reached the boundary since $t=0$.
Both advection examples use the SSP RK3 stepper in
`include/tensorfem/tensor_fem_explicit.hpp`.

Build and run from the repository root:

```sh
make example_advection_star
./example_advection_star_cpu.out
./example_advection_star_cpu.out --refinement 1 --theta 2.356194490192345
```

`--refinement` uniformly refines each patch; `--order` selects the DG order.
At refinement level $r$ and order $p$, each patch has
$[2^{r+1}(p+1)]^2$ degrees of freedom. Sparse assembly and compression remove
the former 1600-DOF patch limit; memory and solver cost determine the practical
resolution. Refinement 4 at order 1 (4096 DOFs per patch) is covered in CI.
`--theta` controls the transport direction. `--cfl` and `--implicit_cfl`
control separate time grids. Scheme flags `--explicit_tt`, `--explicit_full`,
and `--implicit_tt` select a subset; with no scheme flags all three run.
`--implicit_method` accepts `sdirk2`, `midpoint`, or `backward_euler`.
Backward Euler may need a smaller `--implicit_cfl` because of its first-order
time error.

`--max_l2_error` bounds every enabled scheme's absolute L2 error;
`--max_scheme_difference` bounds the explicit pair, and
`--max_implicit_difference` bounds either explicit versus implicit pair.
The block AMEn options are `--amen_tolerance`, `--max_implicit_residual`,
`--amen_initial_sweeps`, `--amen_max_sweeps`, `--amen_kickrank`, and
`--amen_max_direct_solve_size`. The reported `operator_error` compares a
fixed probe under the compressed block operator and the assembled MFEM update.
`block_nonzeros` counts the nonzero blocks, including patch couplings.

The block solver starts with one AMEn sweep, internal tolerance `1e-2`, and
enrichment rank 1. It independently measures each stage's relative residual
and retries with more sweeps, up to 20, if that residual exceeds `1e-2`.
This follows the Cartesian example's practice of using the residual as a
solve guard while judging accuracy from final L2 errors and scheme
comparisons. The dense local solve threshold is 800. Use the AMEn flags to
tighten the solve if a different case needs it.

Normal runs save `example_advection_star.mesh` and
`example_advection_star.gf` for GLVis. CI builds suppress these files so its
cases can run concurrently.

To watch time stepping, start `glvis` on the same host and add `--visualize`
to the example command. Each enabled scheme gets its own window, updated
after every step. `--visualize_every N` reduces updates to every Nth step;
the initial and final states are always shown. The explicit and implicit
windows advance on their own time grids, with the current time in each title.
Visualization is disabled in CI builds, and an unavailable GLVis server does
not stop the solve.

The `ci.yaml` cases cover all eight cardinal and diagonal directions, an
equivalent negative angle and a full turn, orders 0–2, order 4 at refinement 2,
and refinement 4 at orders 0 and 1. They also exercise each scheme on its own,
midpoint and backward Euler, a shorter pulse, and a run after the inflow pulse ends. Every case has
an L2 error limit; enabled scheme pairs are checked against one another.
The separate `test_sparse_tt` executable checks rectangular matrices, scattered
support, duplicate and cancelling entries, and both SVD truncation tolerances.

The sparse compressor in `include/tensorfem/sparse_tt.hpp` groups matrix
coordinates into the TT unfolding $(\mathrm{row}_0,\mathrm{col}_0)$ versus
$(\mathrm{row}_1,\mathrm{col}_1)$. It performs an SVD of only occupied rows and
columns, then embeds the factors into full TT cores. Removing zero rows and
columns preserves singular values. Compression still uses relative tolerance
`1e-12` and absolute tolerance zero; there is no additional sparsity threshold
or randomized approximation. For example, at refinement 3/order 1, a full
1024 × 1024 unfolding reduces to 124 × 124 for diagonal blocks and 64 × 64
for interface blocks. A second TT rounding pass is unnecessary.

Patch indexing and vector conversion live in `star_advection_layout.hpp`;
sparse assembly and block operators live in `star_advection_operators.hpp`.
The main `star_advection.hpp` retains the pulse model and implicit time loop.

CPU release measurements below are medians of two sequential runs per case,
using the same compiler, mesh, operator, and compression tolerance. Setup here
means mass-inverted patch assembly plus TT compression. Peak RSS includes mesh,
MFEM matrices, boundary source, and the completed TT operator, before stepping.

| Refinement / order | Dense setup | Sparse setup | Speedup | Dense / sparse peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 2 / 1 | 0.171 s | 0.00478 s | 36× | 28 / 12 MiB |
| 3 / 1 | 8.81 s | 0.0248 s | 355× | 273 / 19 MiB |
| 4 / 0 | 8.71 s | 0.00561 s | 1553× | 274 / 18 MiB |

MFEM advection and mass assembly are additional costs: about 0.0145 s at
refinement 3/order 1 and 0.0236 s at refinement 4/order 0. Including mesh,
MFEM assembly, source construction, and compression, total setup drops from
8.83 s to 0.0444 s and from 8.75 s to 0.0439 s, respectively. At refinement
4/order 1, the new patch assembly plus compression takes about 0.13 s.
These are setup speedups; time stepping has separate costs.

To measure the current assembly and compression path, run a short solve and
read its timing fields:

```sh
make example_advection_star
./example_advection_star_cpu.out --refinement 3 --end_time 0.02 --explicit_tt
```

`block_assembly_seconds` measures sparse patch assembly including element mass
inverses; `tt_compression_seconds` measures active unfolding construction, SVD,
and core embedding. Their sum is `setup_seconds`. `operator_entries` counts
stored nonzero matrix entries, and `reduced_unfolding_entries` sums the active
matrix sizes sent to SVD. `max_active_rows`, `max_active_cols`, and
`max_operator_rank` report the largest unfolding dimensions and retained rank.
For very large cases the active SVD and TT core storage still grow with
refinement; sparse assembly removes the full dense patch cost but does not
make compression independent of resolution.
