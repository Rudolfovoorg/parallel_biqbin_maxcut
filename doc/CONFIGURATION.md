# Configuration file

`python -m biqbin` and every `biqbin_*.py` script read their settings from one file:

1. The file that `--config FILE` names. `-p` and `--params` are older names of this option.
2. Without the option, `params.toml` in the current directory.
3. If that does not exist, the text file `params` in the current directory.

Files are never combined. What the file leaves out has its default, and other options on the command
line win over the file. Without any file, everything has its default.

[`params.toml`](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/params.toml) in the
repository root lists the options and [solver parameters](#solver-parameters) with their defaults.
Edit it to change the settings of every run that you start there.

- A file whose name ends in `.toml` can set all options. Any other file is a
  [text file](#text-file) with solver parameters only.
- With `-v`, the run logs which file it uses: `using the config file 'params.toml'`.
- The Python API does not read `params.toml`. Give a solver its values as arguments.

## A file for one run

With a file of its own, you can repeat a run. Save this example as `run.toml`:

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

In a script such as `biqbin_qubo.py`, `problem` can be left out; if it is there, it must be the
problem type that the script solves. Leave it out of a `params.toml` that you use for several
problem types.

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
| `[solver]` | `time` | time limit | `0`, no limit |
| | `solution` | path of an [initial solution file](PROBLEM_INSTANCE_FORMATS.md#initial-solution-file) | none |
| | `collect-root-data` | `true` or `false` | `false` |
| `[solver.parameters]` | name of a [solver parameter](#solver-parameters) | number, or `true` or `false` | the value in the shipped `params.toml` |
| `[writer]` | `output` | path of the output file | `<problem instance>.output.json` |
| | `overwrite` | `true` or `false` | `false` |

The built-in readers and solutions have no options, so `[reader]` and `[solution]` have keys only
for [custom components](#custom-components).

- **Time limit:** `time` has the syntax of `-t`: `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM` or
  `D-HH:MM:SS`. `time = 90` is 90 minutes. A value with a colon or a dash needs quotes:
  `time = "1:30:00"`.
- **Relative paths** start at the current directory, not at the directory of the config file.
- **Shared file system:** every MPI rank reads the file, so all of them must be able to open it. If
  a rank does not find `params.toml`, it takes the solver parameters and the time limit from rank 0,
  but its other options, such as `solver`, have their defaults. If only some ranks can open a file
  named with `--config`, the others print the error and the job can hang, so check that every node
  sees the file.

A mistake in the file, such as an unknown key or a wrong value, is reported with the file, the
table and the key before MPI starts.

## Solver parameters

The table `[solver.parameters]` sets the parameters of the algorithm, such as the number of
iterations. The README lists
[all parameters and their defaults](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/README.md#solver-parameters).
Change them in `params.toml`, which lists every parameter, or write only the ones that you want to
change to a file of your own. Save this example as `parameters.toml`:

```toml
[pipeline]
problem = "qubo"

[solver]
time = "1:30:00"

[solver.parameters]
max_bundle_iter = 20
violated_TriIneq = 0.01
include_Hepta = false
```

```bash
mpiexec -n 3 python -m biqbin --config parameters.toml \
  tests/qubos/40/kcluster40_025_10_1.json
```

Rules for the table:

- **Names** are spelled as in `params.toml`, with `_` and not `-`. Upper and lower case matter.
- **Numbers** are from 0 up. Only `violated_TriIneq` can have a fraction. `branchingStrategy` is `0`
  or `1`.
- **On or off:** `adjust_TriIneq`, `include_Pent`, `include_Hepta`, `root` and `use_diff` are `true`
  or `false`. `1` and `0` also work.
- **`TriIneq`** works only with `adjust_TriIneq = false`. By default `adjust_TriIneq` is `true`, and
  BiqBin sets `TriIneq` to 10 times the number of vertices of the Max-Cut problem. `TriIneq` in the
  table is therefore an error while `adjust_TriIneq` is `true`.
- **The time limit** is not a parameter here. Use `time` in `[solver]`.
- **Position:** keys of `[solver]`, such as `time`, go above the line `[solver.parameters]`.

### Text file

The text file has one `name = value` per line, like the file
[`params`](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/params), which
`biqbin_executable` also reads:

```bash
mpiexec -n 3 python -m biqbin --problem qubo --config params \
  tests/qubos/40/kcluster40_025_10_1.json
```

Write `1` or `0` for on or off. A wrong value stops the run before the solve. An unknown name gives a
warning, and the line is skipped. `time_limit` has no effect; use `-t`.

## Overriding the file

An option on the command line wins over the file: with `time = 90` in the file, `-t 30` gives 30
minutes. To turn off a flag that the config file sets, use `--no-optimize`, `--no-collect-root-data` or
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
