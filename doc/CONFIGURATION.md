# Configuration file

A TOML file can hold the command-line options of a run, so that you can repeat the run with
`--config`. Save this example as `run.toml`:

```toml
[pipeline]
problem = "qubo"
verbose = 1
log-dir = "run-logs"

[problem]
optimize = true

[solver]
time = "1:30:00"
collect-root-data = true

[writer]
output = "qubo_result.json"
overwrite = true
```

Then run it from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_NUM_THREADS=1
mpiexec -n 3 python -m biqbin --config run.toml \
  tests/qubos/40/kcluster40_025_10_1.json
```

The problem instance is not a key. It stays on the command line.

`python -m biqbin` and every `biqbin_*.py` script accept `--config`. A file is used only when
`--config` names it. In a script, `problem` can be left out; if it is there, it must be the
problem type that the script solves.

## Tables and keys

Every table and every key is optional. A key is the long name of an option without `--`, and
`log-dir` and `log_dir` are the same key. Only the keys of
[`[solver.parameters]`](#solver-parameters) are not options.

| Table | Key | Value | Default |
| --- | --- | --- | --- |
| `[pipeline]` | `problem` | `"maxcut"`, `"qubo"` or `"bqp"` | none; required by `python -m biqbin` here or as `--problem` |
| | `format` | [reader name](PROBLEM_INSTANCE_FORMATS.md#cli-command-examples) or `"module:Class"` | `"json"`; `"bqp"` for BQP |
| | `solver` | `"default"` (the built-in solver), another registered name or `"module:Class"` | `"default"`; `"dwave-sa"` in `biqbin_heuristic.py` |
| | `writer` | `"json"` (the built-in writer) or `"module:Class"` | `"json"` |
| | `verbose` | `0` for warnings, `1` for INFO, `2` for DEBUG | `0` |
| | `log-dir` | directory, or `true` for `<input stem>.logs` | no log files |
| `[problem]` | `optimize` | `true` or `false` | `false` |
| `[solver]` | `params` | path of the [solver parameter file](#solver-parameters) | `"params"`, if that file exists |
| | `time` | time limit | `0`, no limit |
| | `solution` | path of an [initial solution file](PROBLEM_INSTANCE_FORMATS.md#initial-solution-file) | none |
| | `collect-root-data` | `true` or `false` | `false` |
| `[solver.parameters]` | name of a [solver parameter](#solver-parameters) | number | value from the parameter file, or the built-in default |
| `[writer]` | `output` | path of the output file | `<problem instance>.output.json` |
| | `overwrite` | `true` or `false` | `false` |

The built-in readers and solutions have no options, so `[reader]` and `[solution]` have keys only
for [custom components](#custom-components).

- **Time limit:** `time` has the syntax of `-t`: `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM` or
  `D-HH:MM:SS`. `time = 90` is 90 minutes. A value with a colon or a dash needs quotes:
  `time = "1:30:00"`.
- **Relative paths** start at the current directory, not at the directory of the config file.
- **Shared file system:** every MPI rank reads the config file, so all of them must be able to
  open it. They must also be able to open a solver parameter file that you name.

A mistake in the file, such as an unknown key or a wrong value, is reported with the file, the
table and the key before MPI starts.

## Solver parameters

The table `[solver.parameters]` sets the parameters of the algorithm, such as the number of
iterations. The README lists
[all parameters and their defaults](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/README.md#solver-parameters).
Save this example as `parameters.toml`:

```toml
[pipeline]
problem = "qubo"

[solver]
time = "1:30:00"

[solver.parameters]
max_bundle_iter = 20
violated_TriIneq = 0.01
```

```bash
mpiexec -n 3 python -m biqbin --config parameters.toml \
  tests/qubos/40/kcluster40_025_10_1.json
```

Write only the parameters that you want to change. A later step replaces the values of an earlier
one:

1. The built-in defaults. They are the same as in the `params` file that comes with BiqBin.
2. The parameter file that `-p` names or, without `-p`, the `params` key of `[solver]`. If neither
   is given, the file `params` in the current directory is used if it exists.
3. The table `[solver.parameters]`. It also wins over a file that `-p` names.

Rules for the table:

- **Names** are spelled as in the parameter file, with `_` and not `-`. Upper and lower case matter.
- **Values** are numbers from 0 up. Only `violated_TriIneq` can have a fraction. Write `1` or `0`
  to turn something on or off, not `true` or `false`. `branchingStrategy` is `0` or `1`.
- **`TriIneq`** works only with `adjust_TriIneq = 0`. By default `adjust_TriIneq` is 1, and BiqBin
  sets `TriIneq` to 10 times the number of vertices of the Max-Cut problem. `TriIneq` in the table
  is therefore an error while `adjust_TriIneq` is 1.
- **The time limit** is not a parameter here. Use `time` in `[solver]`. A `time_limit` in the
  parameter file has no effect.
- **Position:** keys of `[solver]`, such as `time`, go above the line `[solver.parameters]`.

A wrong value in the parameter file also stops the run before the solve. An unknown name in that
file gives a warning, and the line is skipped.

## Precedence

The command line wins over the config file, and the config file wins over the default. For
example, for the time limit:

| Config file | Command line | Result |
| --- | --- | --- |
| | | no limit, the default |
| `time = 90` | | 90 minutes |
| `time = 90` | `-t 30` | 30 minutes |

[Solver parameters](#solver-parameters) have their own order.

To turn off a flag that the config file sets, use `--no-optimize`, `--no-collect-root-data` or
`--no-overwrite`:

```bash
mpiexec -n 3 python -m biqbin --config run.toml --no-overwrite \
  tests/qubos/40/kcluster40_025_10_1.json
```

`-v` adds to `verbose`: with `verbose = 1`, one `-v` gives DEBUG. The command line cannot lower
`verbose` or switch off a `log-dir`.

## Custom components

The options of a [custom component](CUSTOM_SOLVER.md#adding-your-own-options) are keys of its
table. For a solver with a `--heuristic-runs` option:

```toml
[pipeline]
problem = "qubo"
solver = "my_solver:RepeatedHeuristicSolver"

[solver]
heuristic-runs = 5
```

- Each on/off flag (`store_true`) of a custom component also gets a `--no-` option.
- Give an option on the command line if it takes several values or is registered as required.
- Mutually exclusive options are checked against each other only when both are on the command line.
- A config value goes through the option's `type` and `choices`, but a custom `argparse.Action` is
  not called for it.
