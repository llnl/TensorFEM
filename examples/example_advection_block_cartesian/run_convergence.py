#!/usr/bin/env python3
"""Check block TT/full advection errors and report rates under mesh refinement."""

import argparse
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_error(output, name):
    """Read a finite, positive exact-solution L2 error from the driver summary."""
    match = re.search(rf"\b{name}=([0-9.eE+-]+)", output)
    if match is None:
        raise RuntimeError(f"Missing {name}:\n{output}")
    value = float(match.group(1))
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(f"Invalid {name}: {value}")
    return value


def main():
    """Run matched explicit schemes, print L2 rates, and reject insufficient decay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "example_advection_block_cartesian_cpu.out")
    parser.add_argument("--refinements", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--theta", type=float, default=math.pi / 4)
    parser.add_argument("--min-rate", type=float, default=1.0,
                        help="Require each observed rate to exceed this value; zero requires decay.")
    args = parser.parse_args()
    if (len(args.refinements) < 2 or args.refinements[0] < 0 or
            any(b <= a for a, b in zip(args.refinements, args.refinements[1:]))):
        parser.error("Provide at least two increasing nonnegative refinement levels.")
    if not math.isfinite(args.min_rate) or args.min_rate < 0:
        parser.error("--min-rate must be finite and nonnegative.")
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error("Build first: make example_advection_block_cartesian")

    previous = None
    print("refinement  tt_l2_error  full_l2_error  tt_rate  full_rate", flush=True)
    for level in args.refinements:
        result = subprocess.run(
            [str(binary), "--refinement", str(level), "--order", str(args.order),
             "--theta", str(args.theta), "--end_time", "3.5",
             "--function_duration", "2", "--explicit_tt", "--explicit_full"],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=180)
        if result.returncode:
            raise RuntimeError(f"Refinement {level} failed:\n{result.stdout}")
        errors = [read_error(result.stdout, name)
                  for name in ("tt_l2_error", "full_l2_error")]
        # Each uniform refinement halves h; SSP RK3's O(h^3) time error permits
        # the order-one DG spatial error to approach its expected O(h^2) rate.
        rates = ([math.log2(old / new) / (level - previous[0])
                  for old, new in zip(previous[1], errors)] if previous else None)
        rate_text = "  ".join(f"{rate:.3f}" for rate in rates) if rates else "-  -"
        print(f"{level:10d}  {errors[0]:.6e}  {errors[1]:.6e}  {rate_text}", flush=True)
        if rates and any(rate <= args.min_rate for rate in rates):
            raise RuntimeError(f"Refinement {level}: L2 rate must exceed {args.min_rate}.")
        previous = (level, errors)


if __name__ == "__main__":
    main()
