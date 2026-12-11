
# TensorFEM

[![GitHub release](https://img.shields.io/github/release/llnl/tensorfem.svg)](https://github.com/llnl/tensorfem/releases/latest)

The purpose of this research library is to demonstrate how to combine [BoBa](https://github.com/llnl/BoBa) and [MFEM](https://mfem.org/) to solve PDEs.
It is a highly experimental codebase that is likely to change frequently.


## Citation
Please use this citation when citing TensorFEM.
```
  @misc{tensorfemlibrary,
    title  = {TensorFEM: Tensor Finite Element Solvers},
    author = {Guthrey, Pierson and
              Sands, Willian and
              Walton, Steven and
              Hollett, Max and
              Haut, Terry},
    url    = {https://github.com/llnl/tensorfem},
    year   = {2026},
    howpublished = {[Computer Software] \url{https://doi.org/10.11578/dc.20260817.1}},
    abstractNote = {The purpose of this research library is to demonstrate how to combine the BoBa tensor library and MFEM finite element library to enable tensorized finite element methods.},
    doi = {10.11578/dc.20260817.1}
  }
```

# License

TensorFEM is distributed under the Apache-2.0 with LLVM exception License. See [LICENSE](LICENSE) for
the full terms and [NOTICE](NOTICE) for the LLNL/DOE government notice.

LLNL-CODE-2023234

## Installation

Please see [tpls/README.md](tpls/README.md) to install the third-party libraries (TPLs).

## Examples

Before starting with TensorFEM, we recommend that you are familiar with BoBa and MFEM.

The [advection example](examples/example_advection/README.md) solves an advection problem with a zero initial condition and prescribed boundary conditions using explicit tensor train, explicit full, and implicit AMEn schemes. Its README describes the equations, scheme options, accuracy checks, and convergence sweep.

Start GLVis with `glvis` in a separate terminal on the same host before using `--visualize`.
Note - on LC systems you must launch the glvis server on the same node on which you are running the TensorFEM executable. 
```
make example_advection
./example_advection_cpu.out --visualize --resolution 8 --end_time 0.1 --theta 0.7853981633974483
```
The example also saves `example_advection.mesh` and `example_advection.gf`.
To view them without a server, run `glvis -m example_advection.mesh -g example_advection.gf`.

Once you have the GLVis plots of the solution, we recommend the following options:
- Flatten the plot (Hold Ctrl -)
- Turn off the light (l)
- F7 for setting the bounds is also helpful.
