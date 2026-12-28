# Biqbin Problem Instance Formats

Biqbin support different file formats for both **Max-Cut** and **Qubo** solvers:

- `JSON` dictionary with `scipy.sparse.coo_matrix`
- `MatrixMarket` format, both [sparse and dense](https://math.nist.gov/MatrixMarket/formats.html)
- `Edge-Weight list` found also in the [Stanford GSet](https://web.stanford.edu/~yyye/yyye/Gset/)

QUBO only:

- `QPLIB` file format for "QBN" instances, found [here](https://qplib.zib.de/).

Max-Cut weights must be integers. For QUBO and dense/sparse QBO inputs, BiqBin
first symmetrizes the objective matrix as `(Q + Q.T) / 2`. If its coefficients
are not integers, it tries multiplying by two once. If they are still not
integers, the input is rejected; coefficients are never rounded.

For example, `[[1, 3], [0, -2]]` is accepted: its symmetrized off-diagonal
coefficients are `1.5`, so the internal objective is doubled. In contrast,
`[[1, 0.5], [0, -2]]` is rejected because doubling leaves coefficients of `0.5`.
Reported objectives use the original units and include the original offset.
This scaling is separate from the optional GCD optimization of Max-Cut weights.
Direct `ProblemBQP(F, c, A, b, ...)` inputs retain their integer requirements;
QBO readers use `ProblemBQP.from_qubo` for the objective conversion.

### CLI command examples

By default both solvers try to load the [JSON format](#json-input-example) format, but this can be set with the `--format` optional parameter:

```bash
mpirun -n 3 python3 biqbin_qubo.py matrixmarket_problem_path --format mm
```

`--format` valid options are:

- `json` for the default [JSON format](#json-input-example)
- `mm` for the [MatrixMarket format](#matrix-market-format)
- `ew` for the [Edge-Weight list format](#edge-weight-list-input-example)

QUBO also supports:

- `qplib` for the [qplib file format](#qplib-format-for-qubos)

BQP has its own formats:

- `bqp`, the default, for the [BQP text format](BQP_INPUT_EXAMPLE.md)
- `json` for the [BQP JSON format](BQP_INPUT_EXAMPLE.md)
- `dense` for a QBO JSON file with dense matrices, such as `tests/bqp/kcluster40_025_10_1_QBO_dense.json`
- `sparse` for a QBO JSON file with sparse matrices, such as `tests/bqp/kcluster40_025_10_1_QBO_sparse.json`

`--format` also takes `module:Class` for [your own reader class](CUSTOM_SOLVER.md#running-a-custom-component-without-a-script).

## Python Example

There is a separate Python class for each of the supported formats split between Max-Cut and QUBO data parsers. Implementation is located in [Python data parsers](https://github.com/Rudolfovoorg/parallel_biqbin_maxcut/blob/main/biqbin/data_parsers.py)

```py
# All importable data parsers and solvers
from biqbin import (
    init,
    MaxCutFromJson,  # For MaxCut problems
    MaxCutFromMatrixMarket,
    MaxCutFromEdgeWeights,
    MaxCutSolver,
    QuboFromJson,  # For QUBO problems
    QuboFromMatrixMarket,
    QuboFromEdgeWeights,
    QuboFromQPLIB,
    QUBOSolver,
)

init()  # Call on every MPI rank before creating a solver.
filename = "tests/qubos/40/kcluster40_025_10_1.json"

# They are all used in the same way:
# instantiate with the path to the problem file
data_parser = QuboFromJson(filename)

# call the read() method, which returns a 'Problem' instance for the solver
problem = data_parser.read()
# Instantiate the solver with the returned 'Problem' instance
solver = QUBOSolver(problem)
# Compute the solution
solution = solver.compute()
if solution is not None:  # Result handling runs only on rank 0.
    print(solution)
```

Run Python solver scripts with at least three MPI processes from the repository
root. See the [runnable API example](api/index.md#runnable-qubo-example) for
launch instructions and creating a QUBO directly from a NumPy matrix.

### `FromFile` class

Every reader is a subclass of [`biqbin.FromFile`](api/components.md#biqbin.FromFile), whose constructor takes the filename.
A subclass implements `read()`, which returns a `ProblemMaxCut` or one of its subclasses, such as `ProblemQubo`.
See the [example of your own reader](CUSTOM_SOLVER.md#example-a-reader-and-a-writer).

## Edge-Weight List input example

> **NOTE:** This is the only file format that the C-Version (biqbin_executable) accepts.

Edge weight list format, with the first line containing the number of vertices and edges followed by a space-seperated list of two nodes and weight:

```
3 2
1 2 3
1 3 -4
```

An example of a problem instance with 3 vertices and 2 edges, edge (1, 2) with weight of 3 and edge (1, 3) with weight of -4.

## Json input example

Json serializable dictionary with either a "maxcut" or "qubo" key and a `scipy.sparse.coo_matrix` as value:

MaxCut:

```json
{
  "maxcut": {
    "shape": [2, 2],
    "nnz": 4,
    "row": [0, 0, 1, 1],
    "col": [0, 1, 0, 1],
    "data": [-1, 3, 3, -1]
  }
}
```

QUBO example, it allows optional values:

- an offset (a constant value added to the objective value)
- and the objective sense (true for minimization, false for maximization)

```json
{
  "qubo": {
    "shape": [2, 2],
    "nnz": 4,
    "row": [0, 0, 1, 1],
    "col": [0, 1, 0, 1],
    "data": [-1, 3, 3, -1]
  },
  "offset": 0.0,
  "is_minimization": true
}
```

## Matrix Market format

We support both the coordinate and array format, as [documented here](https://math.nist.gov/MatrixMarket/formats.html).

```
%%MatrixMarket matrix coordinate integer symmetric
5 5 8
1 1 1
2 2 1
3 3 1
1 4 6
4 2 2
4 4 -2
4 5 3
5 5 1
```

## QPLIB format for QUBOs

Qubo problem instances can be loaded from the qplib file, [documented here](https://qplib.zib.de/).
Please note that we only support _"QBN"_ or _"LBN"_ problems, which stands for "Quadratic", "Binary", "No-constraints".

```
tests/qubos/40/kcluster40_025_10_1.json
QBN
minimize
40 # number of variables
780 # number of quadratic terms in the objective
2 1 440.0
3 1 440.0
3 2 440.0
...
0.0 # default value of linear coefficients in objective
40 # number of non-default linear coefficients in objective
1 -595.0
2 -595.0
3 -595.0
...
0.0 # objective constant
1.79769313486232E+308 # value for infinity
0.0 # default variable primal value in starting point
0 # number of non-default variable primal values in starting point
0.0 # default variable bound dual value in starting point
0 # number of non-default variable bound dual values in starting point
0 # number of non-default variable names
0 # number of non-default constraint names
```

## BQP input example

BQP input is explained [here](BQP_INPUT_EXAMPLE.md).

## Initial solution file

The `-s` option takes a JSON file with a solution to start from:

```json
{"initial_estimate": [1, 0, 1]}
```

BiqBin uses it at the root node instead of the heuristic. Every entry is `0` or `1`. The length of
the vector depends on the problem type:

| Problem type | Entries |
| --- | --- |
| Max-Cut | One per node. BiqBin fixes the last node to `0` and ignores its entry. If that entry is `1` in your solution, swap `0` and `1` in the whole vector. |
| QUBO | One per variable. |
| BQP | One per variable. |

BiqBin stops with an error if the vector has the wrong length or an entry other than `0` or `1`, or
if a BQP vector does not satisfy `A @ x = b`.

For example, to start a QUBO run from a solution file:

```bash
mpiexec -n 3 python biqbin_qubo.py tests/qubos/40/kcluster40_025_10_1.json \
  -s tests/w_solution/kcluster40_025_10_1.json_initial_solution.json
```
