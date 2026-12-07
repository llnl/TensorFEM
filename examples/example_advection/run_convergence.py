#!/usr/bin/env python3
"""Plot L2 convergence and runtime for explicit and implicit advection."""

import argparse
import math
import os
import re
import signal
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "example_advection_cpu.out"
OUTPUT_DIR = Path(__file__).resolve().parent
# Resolve the boundary values at T=0.1 before assessing the final rates.
RESOLUTIONS = (24, 32, 48, 64, 80, 96, 128, 160, 192)
RATE_TOLERANCE = 0.2
IMPLICIT_ERROR_RATIO_LIMIT = 1.1
THETA = math.pi / 4.0
END_TIME = 0.1
FUNCTION_DURATION = 0.25
EXPLICIT_CFL = 0.5


def metric(output, name, resolution):
    match = re.search(rf"\b{name}=([0-9.eE+-]+)", output)
    if match is None:
        raise RuntimeError(f"Missing {name} for n={resolution}:\n{output}")
    value = float(match.group(1))
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(f"Invalid {name} for n={resolution}: {value}")
    return value


def refinement_rates(resolutions, errors):
    return [
        math.log(errors[i - 1] / errors[i])
        / math.log(resolutions[i] / resolutions[i - 1])
        for i in range(1, len(resolutions))
    ]


def default_amen_direct_solve_size(resolution, implicit_method):
    # Keep small early-stage local systems on BoBa's direct path. The
    # iterative path can throw a tensor-shape error with a lower threshold.
    if implicit_method == "sdirk2":
        thresholds = ((64, 800), (96, 1200), (128, 1800), (160, 2200))
        multiplier = 14
    else:
        thresholds = ((96, 800), (128, 1200), (160, 1800), (192, 2200))
        multiplier = 12
    for max_resolution, direct_solve_size in thresholds:
        if resolution <= max_resolution:
            return direct_solve_size
    return multiplier * resolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", type=int, nargs="+", default=RESOLUTIONS,
                        help="Increasing mesh sizes; defaults reach the explicit second-order regime.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-rate-check", action="store_true",
                        help="Plot a short exploratory sweep without enforcing convergence rates.")
    parser.add_argument("--max-implicit-residual", type=float, default=1.0e-2,
                        help="Relative AMEn residual limit for each stage (default: 1e-2).")
    parser.add_argument("--implicit-method", choices=("midpoint", "sdirk2", "backward_euler"),
                        default="sdirk2", help="Implicit AMEn time integrator (default: sdirk2).")
    parser.add_argument("--implicit-substeps", type=int, default=1,
                        help="Divide the implicit CFL step by this factor (default: 1).")
    parser.add_argument("--implicit-cfl", type=float, default=1.5,
                        help="Implicit CFL scaling, independent of explicit CFL (default: 1.5).")
    parser.add_argument("--amen-initial-sweeps", type=int, default=1,
                        help="AMEn sweeps on the first attempt (default: 1).")
    parser.add_argument("--amen-tolerance", type=float, default=1.0e-3,
                        help="AMEn internal convergence tolerance (default: 1e-3).")
    parser.add_argument("--amen-max-sweeps", type=int, default=20,
                        help="Maximum AMEn sweeps on a retry (default: 20).")
    parser.add_argument("--amen-kickrank", type=int, default=2,
                        help="AMEn residual enrichment rank (default: 2).")
    parser.add_argument("--amen-max-direct-solve-size", type=int,
                        help="Override the mesh-dependent dense local solve threshold.")
    args = parser.parse_args()
    resolutions = args.resolutions
    if (len(resolutions) < 3 or resolutions[0] <= 0
            or any(b <= a for a, b in zip(resolutions, resolutions[1:]))):
        parser.error("Provide at least three positive, strictly increasing resolutions.")
    if not math.isfinite(args.max_implicit_residual) or args.max_implicit_residual <= 0.0:
        parser.error("--max-implicit-residual must be finite and positive.")
    if args.implicit_substeps <= 0:
        parser.error("--implicit-substeps must be positive.")
    if not math.isfinite(args.implicit_cfl) or args.implicit_cfl <= 0.0:
        parser.error("--implicit-cfl must be finite and positive.")
    if not math.isfinite(args.amen_tolerance) or args.amen_tolerance <= 0.0:
        parser.error("--amen-tolerance must be finite and positive.")
    if (args.amen_initial_sweeps <= 0 or args.amen_max_sweeps < args.amen_initial_sweeps
            or args.amen_kickrank <= 0):
        parser.error("AMEn sweep counts and kickrank must be positive.")
    if args.amen_max_direct_solve_size is not None and args.amen_max_direct_solve_size <= 0:
        parser.error("--amen-max-direct-solve-size must be positive.")
    if not BINARY.is_file():
        raise SystemExit("Build first: make example_advection EIGEN_INC_DIR=tpl/BoBa/tpl/eigen")

    # Keep Matplotlib's cache writable on headless systems.
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tensorfem_matplotlib")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    implicit_label = {
        "midpoint": "Implicit midpoint AMEn",
        "sdirk2": "L-stable SDIRK2 AMEn",
        "backward_euler": "Backward Euler AMEn",
    }[args.implicit_method]
    if args.implicit_substeps > 1:
        implicit_label += f" ({args.implicit_substeps} substeps)"
    implicit_label += f", CFL {args.implicit_cfl:g}"
    results = {
        "TT": {"error": [], "runtime": [], "prefix": "tt",
               "label": f"Explicit TT, CFL {EXPLICIT_CFL:g}",
               "color": "blue", "marker": "x", "linestyle": "--"},
        "Full": {"error": [], "runtime": [], "prefix": "full",
                 "label": f"Explicit full, CFL {EXPLICIT_CFL:g}",
                 "color": "black", "marker": "o", "linestyle": "-"},
        "Implicit": {"error": [], "runtime": [], "prefix": "implicit",
                     "label": implicit_label, "color": "tab:red",
                     "marker": "s", "linestyle": "-."},
    }
    compression_times = []
    implicit_steps = []
    amen_calls = []
    direct_solve_sizes = []
    print(f"Running all three schemes for n={', '.join(map(str, resolutions))}...",
          flush=True)
    print(f"{'n':>3} {'TT L2':>9} {'Full L2':>9} {'Implicit L2':>11} "
          f"{'TT s':>9} {'Full s':>9} {'Implicit s':>10} "
          f"{'Steps':>5} {'AMEn':>4} {'Direct':>6} {'Setup s':>9}", flush=True)
    with tempfile.TemporaryDirectory(prefix="example_advection_") as output_dir:
        for n in resolutions:
            direct_solve_size = (args.amen_max_direct_solve_size
                                 if args.amen_max_direct_solve_size is not None
                                 else default_amen_direct_solve_size(n, args.implicit_method))
            run = subprocess.run(
                [str(BINARY), "--resolution", str(n),
                 "--order", "1", "--theta", str(THETA),
                 "--end_time", str(END_TIME),
                 "--function_duration", str(FUNCTION_DURATION),
                 "--cfl", str(EXPLICIT_CFL),
                 "--max_implicit_residual", str(args.max_implicit_residual),
                 "--implicit_method", args.implicit_method,
                 "--implicit_substeps", str(args.implicit_substeps),
                 "--implicit_cfl", str(args.implicit_cfl),
                 "--amen_initial_sweeps", str(args.amen_initial_sweeps),
                 "--amen_tolerance", str(args.amen_tolerance),
                 "--amen_max_sweeps", str(args.amen_max_sweeps),
                 "--amen_kickrank", str(args.amen_kickrank),
                 "--amen_max_direct_solve_size", str(direct_solve_size)],
                cwd=output_dir,
                capture_output=True,
                text=True,
            )
            if run.returncode != 0:
                status = (f"signal {signal.Signals(-run.returncode).name}"
                          if run.returncode < 0 else f"exit code {run.returncode}")
                raise RuntimeError(
                    f"Advection failed at n={n} with {status}:\n"
                    f"{run.stdout}\n{run.stderr}"
                )
            for series in results.values():
                prefix = series["prefix"]
                series["error"].append(metric(run.stdout, f"{prefix}_l2_error", n))
                series["runtime"].append(metric(run.stdout, f"{prefix}_runtime_seconds", n))
            implicit_steps.append(int(metric(run.stdout, "implicit_steps", n)))
            amen_calls.append(int(metric(run.stdout, "amen_solve_attempts", n)))
            direct_solve_sizes.append(direct_solve_size)
            compression_times.append(metric(run.stdout, "tt_compression_seconds", n))
            print(
                f"{n:>3} {results['TT']['error'][-1]:>9.3e} "
                f"{results['Full']['error'][-1]:>9.3e} "
                f"{results['Implicit']['error'][-1]:>11.3e} "
                f"{results['TT']['runtime'][-1]:>9.3e} "
                f"{results['Full']['runtime'][-1]:>9.3e} "
                f"{results['Implicit']['runtime'][-1]:>10.3e} "
                f"{implicit_steps[-1]:>5} {amen_calls[-1]:>4} "
                f"{direct_solve_sizes[-1]:>6} {compression_times[-1]:>9.3e}",
                flush=True
            )

    print("Refinement       TT rate    Full rate    Implicit rate")
    for series in results.values():
        series["rates"] = refinement_rates(resolutions, series["error"])
    for i, (coarse, fine) in enumerate(zip(resolutions, resolutions[1:])):
        print(f"{coarse:>4} -> {fine:<4}     {results['TT']['rates'][i]:>7.3f}"
              f"      {results['Full']['rates'][i]:>7.3f}"
              f"          {results['Implicit']['rates'][i]:>7.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for method in ("Full", "TT", "Implicit"):
        series = results[method]
        rate = series["rates"][-1]
        ax1.loglog(
            resolutions, series["error"], color=series["color"],
            marker=series["marker"], linestyle=series["linestyle"],
            label=f"{series['label']} (finest rate {rate:.2f})",
        )
    reference = [
        results["Full"]["error"][-1] * (resolutions[-1] / n) ** 2
        for n in resolutions
    ]
    ax1.loglog(resolutions, reference, color="gray", linestyle=":",
               label="Second order reference")
    first_order = [
        results["Implicit"]["error"][-1] * (resolutions[-1] / n)
        for n in resolutions
    ]
    ax1.loglog(resolutions, first_order, color="tab:red", linestyle=":",
               label="First order reference")
    ax1.set(title="L2 convergence", xlabel="Elements per direction",
            ylabel="L2 error at T=0.1")
    ax1.set_xticks(resolutions, labels=[str(n) for n in resolutions])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend()
    for method in ("Full", "TT", "Implicit"):
        series = results[method]
        ax2.loglog(
            resolutions, series["runtime"], color=series["color"],
            marker=series["marker"], linestyle=series["linestyle"],
            label=series["label"],
        )
    ax2.set(title="Time stepping runtime", xlabel="Elements per direction",
            ylabel="Time stepping (seconds)")
    ax2.set_xticks(resolutions, labels=[str(n) for n in resolutions])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend()
    fig.suptitle("Explicit and implicit advection convergence and runtime")
    fig.text(0.5, 0.01, "Runtime excludes TT setup, shared assembly, and verification.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.output_dir / "convergence_comparison.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    print("Runtime includes time stepping only; TT setup is reported separately.")
    print(f"Saved {plot_path}", flush=True)
    if args.no_rate_check:
        print("Skipped convergence rate checks.")
    else:
        for method in ("TT", "Full"):
            if any(abs(rate - 2.0) > RATE_TOLERANCE for rate in results[method]["rates"][-2:]):
                raise SystemExit(
                    f"{method}: second-order convergence is not resolved. "
                    f"The last two rates must lie within 2 +/- {RATE_TOLERANCE}; "
                    "refine further and inspect the reported errors."
                )
        if args.implicit_method in ("midpoint", "sdirk2"):
            method_label = "Implicit midpoint" if args.implicit_method == "midpoint" else "SDIRK2"
            if any(abs(rate - 2.0) > RATE_TOLERANCE
                   for rate in results["Implicit"]["rates"][-2:]):
                raise SystemExit(f"{method_label}: second-order convergence is not resolved.")
            if any(implicit_error > IMPLICIT_ERROR_RATIO_LIMIT * full_error
                   for implicit_error, full_error in zip(
                       results["Implicit"]["error"][-2:],
                       results["Full"]["error"][-2:])):
                raise SystemExit(
                    f"{method_label}: final L2 error exceeds explicit full "
                    "by more than 10% on a fine mesh."
                )
            print(f"Explicit and {method_label} schemes show second-order convergence; "
                  "implicit final errors stay within 10% of explicit full.")
        else:
            if any(rate <= 0.0 for rate in results["Implicit"]["rates"][-2:]):
                raise SystemExit("Backward Euler: L2 error did not decrease on the final two refinements.")
            print("Explicit schemes show second-order convergence, and backward Euler error decreases.")


if __name__ == "__main__":
    main()
