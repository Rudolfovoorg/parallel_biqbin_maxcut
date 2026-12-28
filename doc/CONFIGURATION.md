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
`log-dir` and `log_dir` are the same key.

| Table | Key | Value | Default |
| --- | --- | --- | --- |
| `[pipeline]` | `problem` | `"maxcut"`, `"qubo"` or `"bqp"` | none; required by `python -m biqbin` here or as `--problem` |
| | `format` | [reader name](PROBLEM_INSTANCE_FORMATS.md#cli-command-examples) or `"module:Class"` | `"json"`; `"bqp"` for BQP |
| | `solver` | `"default"` (the built-in solver), another registered name or `"module:Class"` | `"default"`; `"dwave-sa"` in `biqbin_heuristic.py` |
| | `writer` | `"json"` (the built-in writer) or `"module:Class"` | `"json"` |
| | `verbose` | `0` for warnings, `1` for INFO, `2` for DEBUG | `0` |
| | `log-dir` | directory, or `true` for `<input stem>.logs` | no log files |
| `[problem]` | `optimize` | `true` or `false` | `false` |
| `[solver]` | `params` | path of the solver parameter file | `"params"` |
| | `time` | time limit | `0`, no limit |
| | `solution` | path of an [initial solution file](PROBLEM_INSTANCE_FORMATS.md#initial-solution-file) | none |
| | `collect-root-data` | `true` or `false` | `false` |
| `[writer]` | `output` | path of the output file | `<problem instance>.output.json` |
| | `overwrite` | `true` or `false` | `false` |

The built-in readers and solutions have no options, so `[reader]` and `[solution]` have keys only
for [custom components](#custom-components).

- **Time limit:** `time` has the syntax of `-t`: `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM` or
  `D-HH:MM:SS`. `time = 90` is 90 minutes. A value with a colon or a dash needs quotes:
  `time = "1:30:00"`.
- **Relative paths** start at the current directory, not at the directory of the config file.
- **Solver parameters** such as `max_bundle_iter` stay in the parameter file, which `params` names.
  Its `time_limit` has no effect here; use `time`.
- **Shared file system:** every MPI rank reads the config file, so all of them must be able to
  open it.

A mistake in the file, such as an unknown key or a wrong value, is reported with the file, the
table and the key before MPI starts.

## Precedence

The command line wins over the config file, and the config file wins over the default. For
example, for the time limit:

| Config file | Command line | Result |
| --- | --- | --- |
| | | no limit, the default |
| `time = 90` | | 90 minutes |
| `time = 90` | `-t 30` | 30 minutes |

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
