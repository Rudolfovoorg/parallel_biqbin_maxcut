# Biqbin Custom Solver Guide

## Overview

`biqbin` exposes four callback methods you can override in a subclass of `MaxCutSolver`, `QUBOSolver` or `BQPSolver` to plug in custom SDP bounds and heuristics at different points in the branch-and-bound tree.

| Method | When it runs | Purpose |
|---|---|---|
| `initial_sdp_bound` | Root node only | Upper bound (SDP relaxation) |
| `initial_heuristic` | Root node only | Lower bound (feasible solution) |
| `sdp_bound` | All non-root nodes | Upper bound (SDP relaxation) |
| `heuristic` | All non-root nodes | Lower bound (feasible solution) |

Callbacks operate on the internal Max-Cut maximization problem, including when
using QUBO or BQP solvers. An SDP callback must return a valid upper bound;
a feasible cut supplies a lower bound.

If `initial_sdp_bound` is not overridden, `sdp_bound` is used on the root node too. Same applies to `initial_heuristic` / `heuristic`.

---

## The `set_sdp_primal_solution` Requirement

Biqbin requires a primal SDP solution matrix (a PSD matrix `X` with entries in the range [-1, 1]) to be set before it runs. The default `sdp_bound` sets this internally.

**If you override `sdp_bound`, you must call `self.set_sdp_primal_solution` before returning.**

```python
def sdp_bound(self, node, P0, P, *args, **kwargs) -> float:
    # ... your SDP routine ...
    X = np.identity(P.n)  # your PSD matrix of shape (P.n, P.n)
    self.set_sdp_primal_solution(X)
    return my_sdp_value
```

---

## Method Signatures

```python
def initial_sdp_bound(self, node: BabNode, P0: Problem, P: Problem, *args, **kwargs) -> float: ...


def sdp_bound(self, node: BabNode, P0: Problem, P: Problem, *args, **kwargs) -> float: ...


def initial_heuristic(self, L: np.ndarray, *args, **kwargs) -> npt.NDArray[np.int32]: ...


def heuristic(self, L: np.ndarray, *args, **kwargs) -> npt.NDArray[np.int32]: ...
```

- `node` — current B&B node
- `P0` — original (full) problem (`P0.n` is the size of the full problem `P0.L` is the Laplacean of the full problem)
- `P` — subproblem at the current node (`P.n` is its size, `P.L` is its Laplacian)
- `L` — Laplacian matrix passed to heuristics; returned vector must be of length `L.shape[0] - 1` (`P.n - 1`)

Heuristic return values must be integer binary vectors (`dtype=np.int32`).

---

## Example

The example shows if all of the options are overwritten, but any of these can be used or not

```python
class CustomSolver(QUBOSolver):
    def initial_sdp_bound(self, node, P0, P, *args, **kwargs) -> float:
        # Compute the SDP relaxation value and SDP primal solution X
        bound, X = custom_root_sdp(P.L)
        self.set_sdp_primal_solution(X)  # set it before leaving the function
        return bound

    def initial_heuristic(self, L, *args, **kwargs) -> npt.NDArray[np.int32]:
        # Run heuristic on root and return a binary 0-1 solution vector of size L.shape[0] - 1
        x = custom_root_heuristic(L)
        return x

    def sdp_bound(self, node, P0, P, *args, **kwargs) -> float:
        # Compute the SDP relaxation value and SDP primal solution X
        bound, X = custom_sdp(P.L)
        self.set_sdp_primal_solution(X)  # set it before leaving the function
        return bound

    def heuristic(self, L, *args, **kwargs) -> npt.NDArray[np.int32]:
        # Run heuristic and return a binary 0-1 solution vector of size L.shape[0] - 1
        x = custom_heuristic(L)
        return x
```

## Running a custom component without a script

`python -m biqbin` and the `biqbin_*.py` scripts load your own classes by name. Give
`--solver`, `--format` (the reader) or `--writer` the value `module:Class`:

```bash
export OPENBLAS_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_NUM_THREADS=1
mpiexec -n 3 python -m biqbin --problem qubo \
  --solver biqbin_heuristic:QuboDwaveSampler \
  tests/qubos/40/kcluster40_025_10_1.json
```

This example needs the `dwave-samplers` package, which `requirements-dev.txt` installs.

The module must be importable on every MPI rank. If only some ranks can import it, the others print
the error and the job can hang, so check that every node can import the module. `python -m biqbin`
searches the current directory. A script such as `biqbin_qubo.py` searches its own directory.

A class that cannot be imported, or that does not fit the problem type, is reported as a
command-line error before MPI starts. A writer that subclasses `ToFile` directly is not checked
against the problem type, so make sure that it fits.

### What the command line expects

- **Solver:** subclass `MaxCutSolver` for `--problem maxcut`, `QUBOSolver` for `qubo` or `BQPSolver`
  for `bqp`.

    The constructor must accept the problem and the keywords `params`, `time_limit`,
    `initial_estimate`, `collect_heuristic_root_data` and `collect_sdp_bound_root_data`. If it needs
    other arguments, override [`from_args`](#adding-your-own-options).

    `params` is the path of a text file or a mapping of parameter values, such as
    `{"max_bundle_iter": 20}`. Pass it on to `super().__init__()` unchanged. Setting `self.params`
    later has no effect.

    The command line calls `solve()`, not `compute()`, so an overridden `compute()` does not run. To
    use your own result class, set
    [`solution_class`](api/solvers.md#biqbin.MaxCutSolver.solution_class) on the solver.

- **Reader:** subclass [`biqbin.FromFile`](api/components.md#biqbin.FromFile) or one of the readers
  in `biqbin`. Set `problem_class` to the class that `read()` returns, and pass
  `self.optimize_input` on to the problem that `read()` builds. Otherwise `-O` has no effect.
- **Writer:** subclass [`biqbin.ToFile`](api/components.md#biqbin.ToFile) or one of the writers in
  `biqbin`. The constructor takes the solution. `write` must accept `filename`, `overwrite` and
  `with_metadata`, because the command line passes all three. A subclass of `QuboSolutionToJson` or
  `BQPToJson` must also accept `with_maxcut_solution`. Open the file with
  `self.open_output(filename, overwrite)`. It does not replace an existing file unless `overwrite`
  is true, and the filename always ends in `.json`.

### Example: a reader and a writer

Save this file as `my_formats.py` in the repository root. The reader loads a QUBO matrix from a CSV
file. The writer saves only the value, the solution vector and the run time.

```python
import json

import numpy as np

from biqbin import FromFile, ProblemQubo, ToFile


class QuboFromCsv(FromFile):
    problem_class = ProblemQubo

    def read(self):
        return ProblemQubo(
            Q=np.loadtxt(self.filename, delimiter=","),
            offset=0,
            problem_name=self.problem_name,
            is_minimization=True,
            optimize_input=self.optimize_input,
        )


class ShortJson(ToFile):
    def __init__(self, solution):
        self.solution = solution

    def write(self, filename, overwrite=False, with_metadata=True):
        result = {
            "value": self.solution.solution["computed_val"],
            "x": self.solution.solution["x"],
        }
        if with_metadata:
            result["seconds"] = self.solution.meta_data["time"]
        with self.open_output(filename, overwrite) as file:
            json.dump(result, file)
```

Create a small instance and solve it:

```bash
printf '%s\n' "-1,2,0" "2,-1,2" "0,2,-1" > small.csv
mpiexec -n 3 python -m biqbin --problem qubo \
  --format my_formats:QuboFromCsv --writer my_formats:ShortJson \
  small.csv
```

The result is in `small.csv.output.json`: the value is `-2.0` and `x` is `[1, 0, 1]`. See
[solutions](api/solutions.md) for the other fields of a solution.

### Adding your own options

The command line is built from the selected classes through two class methods. Override them
only if your class needs its own options, and call `super()` in both:

- `register_arguments` adds the options of the class to the command line. `super()` adds the
  standard ones. Its `parser` is an argument group, so use only `add_argument`,
  `add_mutually_exclusive_group` and `set_defaults`.
- `from_args` builds the object from the parsed options. In a reader, solver, solution or writer,
  pass your own constructor arguments to `super()` as keywords.

Do not give an option a name that is the start of `--problem`, `--format`, `--solver`, `--writer`,
`--config` or `--params`, such as `--write`: the command line reads it as that option.

For example, save this solver as `my_solver.py` in the repository root:

```python
from biqbin import QUBOSolver


class RepeatedHeuristicSolver(QUBOSolver):
    def __init__(self, *args, heuristic_runs: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.heuristic_runs = heuristic_runs

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.add_argument(
            "--heuristic-runs", type=int, default=1, help="times to run the heuristic per call"
        )

    @classmethod
    def from_args(cls, args, problem, **kwargs):
        return super().from_args(args, problem, heuristic_runs=args.heuristic_runs, **kwargs)

    def heuristic(self, L, *args, **kwargs):
        run = super().heuristic
        solutions = [run(L, *args, **kwargs) for _ in range(self.heuristic_runs)]
        return max(solutions, key=lambda x: x @ L[:-1, :-1] @ x)
```

The built-in heuristic uses random numbers, so each run can find a different solution. The built-in
SDP bound can call `heuristic` several times at each node. With `--heuristic-runs 5`, each of these
calls runs the built-in heuristic 5 times and returns the solution with the largest cut, so the runs
multiply. "Heuristic calls" in the summary counts the calls, not the runs. Run it with:

```bash
mpiexec -n 3 python -m biqbin --problem qubo \
  --solver my_solver:RepeatedHeuristicSolver --heuristic-runs 5 \
  tests/qubos/40/kcluster40_025_10_1.json
```

Your own options also work in a [configuration file](CONFIGURATION.md#custom-components).

### Giving a solver its own script

Register the solver under a name with `register_solver`, then call `main`, as
`biqbin_heuristic.py` does. For example, at the end of `my_solver.py`:

```python
from biqbin.pipeline import main, register_solver

if __name__ == "__main__":
    register_solver("qubo", "repeated-heuristic", RepeatedHeuristicSolver)
    raise SystemExit(main(prog="my_solver.py", problem="qubo", solver="repeated-heuristic"))
```

Then run
`mpiexec -n 3 python my_solver.py --heuristic-runs 5 tests/qubos/40/kcluster40_025_10_1.json`.

`main` reads [`params.toml`](CONFIGURATION.md) from the current directory. Its values win over
defaults that your solver sets in `register_arguments`, and a key whose option your class does not
register is an error. To turn this off, call `main(..., default_config=None)`. A default for `params`
is used only in a run without a file.

See [command-line programs](api/entrypoints.md#command-line-programs) for both functions.

#### Updating a script that used `biqbin.argparsers`

`biqbin.argparsers` was removed in 3.0.0. The shortest replacement is `main`, as above. To keep
your own script, use [`parse_args`](api/entrypoints.md#biqbin.pipeline.parse_args) from
`biqbin.pipeline`:

| Before | Now |
| --- | --- |
| `args = ArgParserQubo().parse_args()` | `pipeline, args = parse_args(prog="my_solver.py", problem="qubo", default_config="params.toml")` |
| `args.format(args.problem_instance, ...)` | `pipeline.reader(args.problem_instance, ...)` |
| `args.collect_heur_data` | `args.collect_root_data` |
| your own reader, added to `FORMAT_CHOICES` | `--format module:Class` on the command line |
| your own options, from a parser subclass or `parser.add_argument(...)` | [`register_arguments`](#adding-your-own-options) on the solver; register the solver and pass its name to `parse_args` as `solver` |

For `ArgParserMaxCut` and `ArgParserBQP`, `problem` is `"maxcut"` and `"bqp"`. For
`ArgParserDWaveHeuristic` it is `"qubo"`, without the deprecated flags `-d` and `-i`. The other
attributes of `args` keep their names.

The rest of the script, such as `init()`, the initial solution and saving the result, stays the
same. `--solver` and `--writer` have an effect only if your script uses `pipeline.solver` and
`pipeline.writer`, and `--log-dir` only if it calls
`configure_rank_logging(args.log_dir, get_rank())` after `init()`.

## Logging in custom solvers

Use `biqbin.logger` to report values already computed by callbacks. Enabling DEBUG
must not trigger additional solver or heuristic evaluations. Native diagnostics
use the same logger; compile with `make LOG_LEVEL=DEBUG` to retain DEBUG calls.

A solver run through `python -m biqbin`, a `biqbin_*.py` script or `biqbin.pipeline.main`
gets `--log-dir` without extra code. In a hand-written script, configure rank files after
MPI initialization, before reading or solving the problem:

```python
from biqbin import get_rank, init
from biqbin.logging import configure_rank_logging

init()
configure_rank_logging("my.logs", get_rank())
```

Without `--log-dir`, logs go only to stderr. Bare `--log-dir` selects
`<input stem>.logs` in the current directory; `--log-dir PATH` selects a custom
directory. Put a bare `--log-dir` after the problem instance; before it, the instance
is read as the directory. Each rank appends to its own `rank-NNNNN.log`. Use separate directories
for concurrent jobs. A directory-creation or file-opening failure reports to
stderr and calls `MPI_Abort(10)` so other ranks cannot hang in MPI communication.
See [Native logging](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/README.md#native-logging)
for application configuration and compile-time severity levels.
