# Advection with prescribed values

This example solves linear advection on the unit square:

$$
u_t + \cos(\theta)u_x + \sin(\theta)u_y = 0, \qquad u(x,y,0)=0.
$$

The initial condition is zero. Each boundary side has the same smooth
coordinate function centered at 0.5, multiplied by a time function that is
zero outside its default duration of 0.25. The DG boundary matrix uses
the prescribed values where `(cos(theta), sin(theta))` has a negative dot
product with the outward normal. Other boundary faces use the computed
solution. The exact solution follows the line in direction
`(-cos(theta), -sin(theta))` to its first boundary intersection, evaluates
the prescribed values at the corresponding earlier time, or returns the zero
initial condition if that time precedes zero.

For $r=0.3$ and function duration $D=0.25$ by default, the boundary value is
$[g(x)+g(y)]P(t)$, with

$$
g(s)=
\begin{cases}
\exp\!\left(r^{-2}-(r^2-(s-0.5)^2)^{-1}\right), & |s-0.5|<r,\\
0, & \text{otherwise}
\end{cases}
$$

$$
P(t)=
\begin{cases}
\exp\!\left(4-[(t/D)(1-t/D)]^{-1}\right), & 0<t<D,\\
0, & \text{otherwise}
\end{cases}
$$

`--function_duration` sets $D$, the duration of the prescribed time function.

## Build and run

From the repository root:

```sh
make example_advection
./example_advection_cpu.out --resolution 8 --end_time 0.1
```

With no scheme flags, the example runs and compares all three schemes. Supply
flags to select a subset:

```sh
./example_advection_cpu.out --resolution 8 --end_time 0.1 --max_l2_error 0.04 \
  --max_implicit_difference 0.06
./example_advection_cpu.out --implicit_tt --resolution 8 --end_time 0.1
```

| Flag | Scheme |
| --- | --- |
| `--explicit_tt` | SSP RK3 with a tensor train operator and state |
| `--explicit_full` | SSP RK3 with a full vector and 1D operator factors |
| `--implicit_tt` | L-stable SDIRK2 with tensor train AMEn solves by default; midpoint and backward Euler are selectable |

The DG operator and boundary-condition vector are mass inverted during setup, so
the semidiscrete equation is $\dot u=Au+qP(t)$. For constant coefficients on this
Cartesian mesh, $A=A_x\otimes I+I\otimes A_y$. The example assembles the
two 1D factors and constructs their sum with BoBa's `make_ttm_kronecker_sum`.
Full-vector device application uses BoBa's TTM sum factorization without host
copies. Set `TTMVEC_METHOD=LOWMEM` to select low-memory device full-vector contractions.
The full-vector adapter retains its `1e-14` entry cutoff and requests no SVD
truncation; the TT constructor keeps all factor entries and retains its
existing truncation defaults.
A sparse 2D MFEM assembly checks the factorization.
At $N=64$ and DG order 1, a dense 2D matrix alone would contain
$16{,}384^2$ doubles (2 GiB), before any copies or TT compression.
The default implicit step is the two-stage, second-order, L-stable singly
diagonal implicit Runge–Kutta method (SDIRK2). With
$\gamma=1-1/\sqrt{2}$ and $F(t,u)=Au+qP(t)$, it computes

$$
Y_1=u^n+\gamma\Delta t F(t_n+\gamma\Delta t,Y_1),\qquad
Y_2=u^n+(1-\gamma)\Delta t F(t_n+\gamma\Delta t,Y_1)
       +\gamma\Delta t F(t_{n+1},Y_2),\qquad u^{n+1}=Y_2.
$$

Both stages use the same left-hand operator $I-\gamma\Delta t A$, and
each needs an AMEn solve. SDIRK2 has a stability function that approaches
zero as its argument tends to negative infinity. Use `--implicit_method midpoint`
to select the one-stage,
second-order implicit midpoint method:

$$
(I-\tfrac12\Delta t A)u^{n+1}
=(I+\tfrac12\Delta t A)u^n+\Delta t\,q\,P(t_n+\tfrac12\Delta t).
$$

Midpoint's stability function approaches minus one for the same limit. Use
`--implicit_method backward_euler` to select the original first-order step,
$(I-\Delta t A)u^{n+1}=u^n+\Delta t\,q\,P(t_{n+1})$. The
`--implicit_substeps` option (default 1) divides the implicit CFL time step
without changing the explicit schemes.

All schemes use the same mesh discretization. The explicit time step obeys
$\Delta t_{\rm exp}\leq \mathrm{CFL}\,h/((2p+1)(|\cos\theta|+|\sin\theta|))$,
where $p$ is the DG order and `--cfl` defaults to 0.5. The implicit method
has its own grid:
$\Delta t_{\rm imp}\leq \mathrm{implicit\_CFL}\,h/
((2p+1)(|\cos\theta|+|\sin\theta|)\,\mathrm{substeps})$.
`--implicit_cfl` defaults to 1.5, so the implicit method usually takes about
one third as many steps. The explicit pair should agree to tensor compression
accuracy. Backward Euler has first-order time error, so its result can differ
from SSP RK3 at a finite time step. SDIRK2 and midpoint have second-order
time error, which better matches the mesh discretization error at these
resolutions.
The reusable linear tensor train step and checked AMEn solve live in
`include/tensorfem/tensor_fem_implicit.hpp`, included by `tensor_fem.hpp`.
The shared implicit stages accept a solver callback:

```cpp
state = tensor_fem::step_implicit(state, time, dt,
    tensor_fem::ImplicitMethod::sdirk2, solve_stage);
```

`solve_stage(base, stage_time, stage_dt, guess)` solves
`stage = base + stage_dt * rhs(stage_time, stage)`. Backward Euler, midpoint,
and SDIRK2 support dense, TT, block TT, and caller-defined coupled states.
The callback owns solver convergence, diagnostics, and rounding of solved stages.
`step_linear_implicit` adapts `u' = A u + f(t)`;
`step_linear_implicit_mass` adapts `M u' = K u + f(t)` without forming `M` inverse.
Both linear adapters build their stage operator from the actual step length
and reuse it for both SDIRK2 stages. Block examples use the same shared stages
with their masked AMEn adapter.

Forward Euler and SSP RK3 live in `include/tensorfem/tensor_fem_explicit.hpp`.
Their callback overloads advance `u' = rhs(t, u)`:

```cpp
tensor_fem::step_forward_euler(rhs, time, dt, state);
tensor_fem::step_ssp_rk3(rhs, time, dt, state);
```

The callback returns a state derivative from the stage time and a const state
reference. States use value semantics, addition through `+=`, and scalar scaling
through `*=`; a supplied `round()` method controls ranks after each stage.
This supports dense, TT, block TT, and caller-defined coupled states. The linear
operator/source overloads remain available and forward to these shared stages.

Advection assembly, boundary-condition vectors, and separable operator constructors live in
`include/tensorfem/advection.hpp`. Its `L_matrix_*`
constructors retain their transpose and DGTrace formulation. A trailing optional
`mfem::AssemblyLevel` selects assembly, for example
`L_matrix_2d_mfem(fes, velocity_x, velocity_y, mfem::AssemblyLevel::LEGACY)`.
Omitting it preserves FULL above 1D and LEGACY (MFEM's default) in 1D.

| Assembly level | How MFEM constructs the matrix |
| --- | --- |
| `LEGACY` | Uses the traditional host loops over elements and faces, with standard finite-element trace evaluation. |
| `FULL` | Uses element/face assembly kernels and restriction operators to build the global sparse matrix. This path supports MFEM device execution when the backend and integrators support it. |

Both produce a fully assembled global sparse matrix for the supplied DG form.
The choice changes the assembly implementation; it preserves the specified
volume and flux terms. Mesh, basis, and integrator compatibility can differ
between the paths. FULL follows MFEM's device configuration; BoBa's execution
space is a separate setting.

MFEM also provides `ELEMENT` (stores local dense element matrices), `PARTIAL`
(stores quadrature data), and `NONE` (matrix-free application). Those levels
do not provide the global sparse matrix required by these `L_matrix_*` APIs.
`test_advection_assembly` checks FULL and LEGACY against direct MFEM assembly.

The assembly-level argument is a C++ API setting. The example's `--explicit_full`
and `--explicit_tt` flags select the state representation and time-stepping path.
The example uses the separate nonconservative DG assembly for its discrete update
and operator check. General mesh and mass matrix constructors and element-block mass
inversion remain in `tensor_fem.hpp`.
The example keeps its model in `advection_problem.hpp`, options in
`advection_input.hpp`, operator checks in `advection_operators.hpp`, and
time loops in `advection_explicit.hpp` and `advection_implicit.hpp`.
`advection_verification.hpp` checks and reports the final results; the
`example_advection.cpp` driver assembles and runs the case.

## Checks and output

The program prints `tt_l2_error`, `full_l2_error`, and `implicit_l2_error` for
enabled schemes. `--max_l2_error` applies the same absolute L2 limit to each;
its default value of 0 disables that check. Enabled pairs are compared at the
final time. The explicit pair is also checked after every step. Use
`--max_implicit_difference` to set the final infinity-norm limit for either
explicit versus implicit comparison; its default is 0.1.

For each implicit stage, the example independently checks the relative
linear-system residual. `--max_implicit_residual` sets its limit (default
`1e-2`). This is a solver guard. The final L2 error, CI error bounds, and
final scheme comparisons assess accuracy. AMEn starts with
`--amen_initial_sweeps 1` and retries a stage only when its measured residual
exceeds this limit, doubling the sweep budget up
to `--amen_max_sweeps 20`. Its other defaults are `--amen_tolerance 1e-3`,
`--amen_kickrank 2`, and `--amen_max_direct_solve_size 800`. The last
parameter switches larger local systems to BoBa's iterative local solver.
In this BoBa checkout, a threshold of 600 caused a local tensor shape error
at $N=80$ for midpoint, and a threshold of 800 caused the same error for
SDIRK2 at $N=80$. The script selects larger thresholds where needed.
AMEn may print an internal convergence warning even when the independent
residual check passes; a failed residual check exits with an error. The fixed
AMEn random seed makes runs repeatable. The output reports `implicit_steps`,
`amen_solve_attempts`, and `amen_retried_steps` alongside runtime. SDIRK2
normally makes two AMEn calls per step; `amen_retried_steps` counts time
steps where either stage needed a retry.

The output includes time stepping runtimes for each enabled scheme and a
separate TT setup time (`tt_compression_seconds`, including source compression
and operator construction). For ordinary runs, the final grid
function and mesh are saved as `example_advection.gf` and
`example_advection.mesh`. When several schemes run, the saved grid function
contains the first enabled result in this order: explicit TT, explicit full,
implicit TT. To view a saved solution, run:

```sh
glvis -m example_advection.mesh -g example_advection.gf
```

To watch the solution evolve, start `glvis` on the same host and run the
example with `--visualize`. Each enabled scheme gets its own window, updating
after time steps and skipping the initial state. The explicit
and implicit schemes use their respective time grids; each window title shows
the current time. `--visualize_every N`
shows every Nth step, while always showing the final state.
Visualization is disabled in CI builds. If GLVis is unavailable, the solve
continues and the final files are still saved.

The CI build suppresses these files so cases can run concurrently.

## Convergence sweep

After building the CPU release executable, run:

```sh
python3 examples/example_advection/run_convergence.py
```

The script needs Matplotlib. It runs all three schemes at $\theta=\pi/4$,
DG order 1, and final time 0.1, then writes
`examples/example_advection/convergence_comparison.png`. Its default mesh
resolutions are 24, 32, 48, 64, 80, 96, 128, 160, and 192. The factorized
operator keeps memory use modest. The sweep uses the same `1e-2` AMEn
residual limit as the executable; the script option
`--max-implicit-residual` changes this limit.

To avoid a BoBa local tensor shape error at larger meshes, the script selects
`--amen-max-direct-solve-size` values for midpoint and backward Euler of 800
through $N=96$, 1200 through $N=128$, 1800 through $N=160$, and 2200
through $N=192$. SDIRK2 uses 800 through $N=64$, 1200 through $N=96$,
1800 through $N=128$, 2200 through $N=160$, and 14 times the resolution
above that. Supplying `--amen-max-direct-solve-size` overrides this choice.
When running the executable directly at a larger mesh, supply the
corresponding threshold;
its default remains 800.

The sweep uses SDIRK2 by default. Pass
`--implicit-method midpoint` to compare the one-stage second-order method,
or `--implicit-method backward_euler` to reproduce the first-order run. Pass
`--implicit-cfl 2` to test fewer implicit steps. Use
`--implicit-substeps 2` to halve the implicit step instead. These options
affect only the implicit scheme. The sweep also accepts
`--amen-tolerance`, `--amen-initial-sweeps`, `--amen-max-sweeps`,
`--amen-kickrank`, and `--amen-max-direct-solve-size` for solver experiments.
For midpoint, implicit CFL 2 passed the final-time-0.1 convergence check,
but axis-aligned $N=8$ cases exceeded the default final explicit/implicit
difference limit of 0.1. The default CFL 1.5 passes those cases.

For a quick exploratory plot, choose smaller meshes and skip the asymptotic
rate check:

```sh
python3 examples/example_advection/run_convergence.py \
  --resolutions 8 12 16 --no-rate-check --output-dir /tmp/advection_convergence
```

The plot and table report L2 errors, refinement rates, and time stepping
runtimes for all three schemes. The table also shows implicit step and AMEn
solve counts; the plot includes first- and second-order reference slopes.
On the default sweep, the script checks that the final two
rates for all three schemes are within 0.2 of second order and that the
selected second-order implicit method's L2 errors are at most 10% above
explicit full. With backward Euler selected, it instead checks that the
implicit error decreases, since its first-order time error can dominate
the mesh discretization error.

On one CPU run at $N=192$, DG order 1, $T=0.1$, and $\theta=\pi/4$,
SDIRK2 at implicit CFL 1.5 had final L2 error $1.5101\times10^{-4}$
and took 86.7 seconds for 110 AMEn calls. Midpoint at the same CFL had
error $1.4914\times10^{-4}$ and took 22.7 seconds for 55 calls. Raising
SDIRK2's CFL to 3 reduced its time to 42.1 seconds for 56 calls, with
error $1.5758\times10^{-4}$. These are time stepping measurements on this
host; the default remains SDIRK2 at CFL 1.5 for L-stability and the tested
accuracy across CI cases.
