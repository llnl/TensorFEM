# Star mesh advection with a block operator

This example solves constant-coefficient advection on the five-patch star in
`examples/meshes/star_nurbs.mesh`:

\[
u_t + (\cos\theta,\sin\theta)\cdot\nabla u = 0, \qquad u(x,y,0)=0.
\]

The initial condition is zero. By default, `--bc_type bump` prescribes the
Cartesian advection example's smooth bump at the center of each selected
straight exterior side, multiplied by a time function. Each whole side is
parameterized by $s\in[0,1]$, with the bump centered at $s=0.5$ and support
radius 0.3. Adjacent collinear boundary pieces form one side, so refinement
does not change its center or width. `--bc_type wall_source` instead prescribes
a spatial factor of one along each selected side, using the same time function.
For duration $D$ (default 0.25), the time function is

\[
p(t)=\begin{cases}
\exp\!\left(4-\frac{1}{(t/D)(1-t/D)}\right), & 0<t<D,\\
0, & \text{otherwise}.
\end{cases}
\]

The time function equals one at $t=D/2$. MFEM's DG boundary integrator
uses the prescribed values where $(\cos\theta,\sin\theta)\cdot n<0$, with $n$
the outward normal. The remaining boundary faces use the computed solution.

The mesh has five NURBS macro-patches, initially with a 2 × 2 element grid in
each patch. The example converts its geometry to a nodal space before DG face
assembly. Each patch becomes one row and column of a `boba::BlockOperator`.
Diagonal blocks represent advection within a patch; off-diagonal blocks
couple patch interfaces. The example applies each element's mass inverse to
only the sparse columns coupled to that element, then compresses nonzero
blocks to two-mode tensor-train matrices. No dense patch matrix is constructed.
A full MFEM sparse update supplies an independent check of the block assembly.

By default, explicit SSP RK3 runs with both a full vector and a block tensor
train, and implicit SDIRK2 runs with block AMEn. The two explicit states are
checked after every step; enabled schemes are compared at the final time.
The exact solution follows the line in direction $(-\cos\theta,-\sin\theta)$
to its first boundary intersection. It evaluates the prescribed values at the
corresponding earlier time, or the zero initial condition if the intersection
requires a time before $t=0$.
The advection examples use the SSP RK3 stepper in
`include/tensorfem/tensor_fem_explicit.hpp`.

Build and run from the repository root:

```sh
make example_advection_star
./example_advection_star_cpu.out
./example_advection_star_cpu.out --refinement 1 --theta 2.356194490192345
./example_advection_star_cpu.out --bc_type wall_source --theta 0
```

`--refinement` uniformly refines each patch; `--order` selects the DG order.
At refinement level $r$ and order $p$, each patch has
$[2^{r+1}(p+1)]^2$ degrees of freedom. Sparse assembly and compression remove
the former 1600-DOF patch limit; memory and solver cost determine the practical
resolution. Refinement 4 at order 1 (4096 DOFs per patch) is covered in CI.
`--theta` controls the advection direction. `--cfl` and `--implicit_cfl`
control separate time grids. `--function_duration` sets the prescribed time
function's duration. Scheme flags `--explicit_tt`, `--explicit_full`,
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
the final state is always shown and the initial state is skipped. The explicit and implicit
windows advance on their own time grids, with the current time in each title.
Visualization is disabled in CI builds, and an unavailable GLVis server does
not stop the solve.

The `ci.yaml` cases cover all eight cardinal and diagonal directions, an
equivalent negative angle and a full turn, orders 0–2, order 4 at refinement 2,
and refinement 4 at orders 0 and 1. They also exercise each scheme on its own,
midpoint and backward Euler, a shorter function duration, and a run after the
prescribed time function becomes zero. Both `bump` and `wall_source` are covered. Every case has
an L2 error limit; enabled scheme pairs are checked against one another.
The separate `test_sparse_matrices` executable checks MFEM-to-CSR conversion, sorted
columns, and duplicate and cancelling entries. BoBa's tests cover sparse TT
compression and truncation.
`test_advection_boundary` checks side centers and support, refinement independence,
time modulation, angular exact solutions, and the first intersection on a nonconvex boundary.

The adapter in `include/tensorfem/sparse_matrices.hpp` copies finalized MFEM sparse
matrices to host CSR. Patch assembly calls BoBa's
`compress_sparse_matrix_to_sparse_tt` directly. BoBa groups matrix
coordinates into the TT unfolding $(\mathrm{row}_0,\mathrm{col}_0)$ versus
$(\mathrm{row}_1,\mathrm{col}_1)$. It performs an SVD of only occupied rows and
columns and returns sparse TT cores. Patch assembly uses `boba::to_dense` to
convert those cores to the dense TT matrices stored by this example. Removing
zero rows and columns preserves singular values. Compression still uses relative tolerance
`1e-12` and absolute tolerance zero; there is no additional sparsity threshold
or randomized approximation. For example, at refinement 3/order 1, a full
1024 × 1024 unfolding reduces to 124 × 124 for diagonal blocks and 64 × 64
for interface blocks. A second TT rounding pass is unnecessary.

On CUDA/HIP builds, assembly and sparse compression stay on the host. Patch
assembly copies the resulting dense TT cores to `boba::default_execution_space`,
where block TT applications and time stepping run. MFEM reference calculations
stay on the host. Compression uses `host_space` with the normal backend
compiler; all three patch examples and `test_sparse_matrices` are enabled for CUDA/HIP.

The star, [circle box](../example_advection_circle_box/README.md), and
[empty box](../example_advection_empty_box/README.md) examples
share their implementation in `examples/advection_common/`. Patch indexing
and vector conversion live in `patch_advection_layout.hpp`; sparse assembly
and block operators live in `patch_advection_operators.hpp`.
`patch_advection.hpp` supplies boundary evaluation and the implicit loop;
`patch_advection_driver.hpp` supplies options, assembly, stepping, verification,
and visualization. The Cartesian example also shares `boundary_functions.hpp`.
The CFL scale includes the smallest sampled Jacobian singular value, accounting
for skewed and curved elements in addition to their straight edge lengths.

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
