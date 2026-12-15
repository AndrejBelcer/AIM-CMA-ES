# AIM-CMA-ES

Python implementation accompanying the EMO 2027 submission
**AIM-CMA-ES: Archive-Informed Multi-Objective CMA-ES**,
by Andrej Belcer, Dimo Brockhoff, and Tea Tušar.

AIM-CMA-ES addresses continuous multi-objective optimization, primarily
with two objectives, using an archive of evaluated solutions.

This is an initial research release. Further development of the solver
is planned.

## Installation

Requires Python 3.14 or newer.

From the project root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the examples

[run_algorithm.py](run_algorithm.py) demonstrates three use cases:

- Solving a single problem with `ProblemSolvingPair`.
- Running repeated experiments in parallel with `Run_Solvers_Parallel`.
- Running COCO benchmarks with `GeneratePayloads` and `Run_Coco_Benchmark`.

Run it from the project root:

```bash
python run_algorithm.py
```

The script currently executes all three examples in sequence.
Problem selection, evaluation budgets, repetitions, and worker counts
are specified directly in the script.

Results are saved under `Results/Solver_Results/` for ordinary runs
and `Results/COCO_exdata/` for COCO benchmarks.

## Solver settings

Available settings and their defaults are defined in
[component_parameters.py](src/implementations/optimizer_implementations/aim_cma_es/component_parameters.py).

`AimCma()` creates a solver with default settings. Custom parameter objects
can be passed when instantiating the solver through `archive_parameters`,
`initialization_parameters`, `cma_parameters`, and `refinement_parameters`.

See the paper for the algorithm description.
