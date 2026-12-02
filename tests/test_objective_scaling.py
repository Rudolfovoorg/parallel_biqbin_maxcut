"""Check objective units independently of the QUBO/QBO transformations."""

import itertools
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import mmwrite

from biqbin import (
    BQPFromQBODense,
    BQPFromQBOSparse,
    ProblemQubo,
    QuboFromEdgeWeights,
    QuboFromJson,
    QuboFromMatrixMarket,
    QuboFromQPLIB,
    SolutionBQP,
    SolutionQubo,
)
from biqbin.utils import qubo_to_biqbin_representation, qubo_to_qplib_str

QUBOS = [
    pytest.param([[4, 8, 0], [0, -12, 4], [0, 0, 8]], 1, id="even-triangular"),
    pytest.param([[1, 2, 0], [0, -3, 1], [0, 0, 2]], 2, id="odd-triangular"),
    pytest.param([[1, 2, 0], [2, -3, 1], [0, 1, 2]], 1, id="symmetric-integer"),
    pytest.param([[0.5, 1, 0], [1, -1.5, 0.5], [0, 0.5, 1]], 2, id="symmetric-half"),
    pytest.param([[1, 0.25, 0], [1.75, -3, 2], [0, 0, 2]], 1, id="integer-after-symmetry"),
]


def assignments(n):
    return np.array(list(itertools.product([0, 1], repeat=n)))


def maxcut_result(problem):
    """Find the exact best cut of a tiny transformed instance by enumeration."""
    adjacency = problem.maxcut_adjacency_matrix
    candidates = np.column_stack(
        (assignments(len(adjacency) - 1), np.zeros(2 ** (len(adjacency) - 1)))
    )
    cuts = [np.triu(adjacency, 1)[x[:, None] != x[None, :]].sum() for x in candidates]
    best = int(np.argmax(cuts))
    x = candidates[best].astype(int)
    return {
        "maxcut": {
            "computed_val": float(cuts[best]),
            "x": x.tolist(),
            "solution": (np.flatnonzero(x) + 1).tolist(),
        },
        "meta_data": {},
    }


def write_qbo(path, Q, offset, fmt):
    if fmt == "dense":
        qbo = {"Q": Q.tolist(), "constraints": {"linear": [[[1, 1, 1]], [1]]}}
    else:
        rows, cols = np.nonzero(Q)
        qbo = {
            "Q": [[Q[rows, cols].tolist(), [rows.tolist(), cols.tolist()]], [3, 3]],
            "constraints": {
                "linear": [[[[[1, 1, 1], [[0, 0, 0], [0, 1, 2]]], [1, 3]], [1], "=="]],
                "quadratic": [],
            },
        }
    qbo["offset"] = offset
    path.write_text(json.dumps({"QBO": qbo}))


@pytest.mark.parametrize("Q,scale", QUBOS)
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("minimize", [False, True])
@pytest.mark.parametrize("offset", [-5, 0, 5])
def test_qubo_preserves_original_objective(Q, scale, optimize, minimize, offset):
    Q = np.array(Q)
    original = Q.copy()
    problem = ProblemQubo(Q, offset, "test", minimize, optimize_input=optimize)
    assert problem.objective_scale == scale
    np.testing.assert_array_equal(Q, original)
    np.testing.assert_array_equal(problem.Q, original)
    if optimize and Q[0, 0] == 4:
        assert problem.gcd > 1

    candidates = assignments(len(Q))
    values = [x @ original @ x + offset for x in candidates]
    expected = min(values) if minimize else max(values)
    solution = SolutionQubo(maxcut_result(problem), problem).solution
    x = np.array(solution["x"])
    assert solution["computed_val"] == pytest.approx(expected)
    assert solution["computed_val"] == pytest.approx(x @ original @ x + offset)
    assert solution["offset"] == offset


@pytest.mark.parametrize("Q,scale", QUBOS)
@pytest.mark.parametrize("fmt,reader", [("dense", BQPFromQBODense), ("sparse", BQPFromQBOSparse)])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("offset", [-5, 0, 5])
def test_qbo_readers_preserve_original_objective(tmp_path, Q, scale, fmt, reader, optimize, offset):
    Q = np.array(Q)
    path = tmp_path / "input.json"
    write_qbo(path, Q, offset, fmt)
    problem = reader(str(path), optimize_input=optimize).read()
    assert problem.objective_scale == scale
    assert problem.offset == offset
    # Check every assignment, including ones that exercise off-diagonal terms.
    for x in assignments(len(Q)):
        assert (x @ problem.F @ x + problem.c @ x) / scale == pytest.approx(x @ Q @ x)

    expected = min(x @ Q @ x + offset for x in assignments(len(Q)) if sum(x) == 1)
    solution = SolutionBQP(maxcut_result(problem), problem).solution
    x = np.array(solution["x"])
    assert solution["feasible_solution"]
    assert sum(x) == 1
    assert solution["computed_val"] == pytest.approx(expected)
    assert solution["computed_val"] == pytest.approx(x @ Q @ x + offset)
    assert solution["offset"] == offset


@pytest.mark.parametrize("fmt", ["json", "mm", "ew", "qplib"])
def test_all_qubo_readers_accept_conditional_scaling(tmp_path, fmt):
    Q = np.array([[0.5, 3, 0], [0, -1.5, 1], [0, 0, 2]])
    path = tmp_path / ("input.mtx" if fmt == "mm" else f"input.{fmt}")
    readers = {
        "json": QuboFromJson,
        "mm": QuboFromMatrixMarket,
        "ew": QuboFromEdgeWeights,
        "qplib": QuboFromQPLIB,
    }
    if fmt == "json":
        path.write_text(json.dumps(qubo_to_biqbin_representation(Q)))
    elif fmt == "mm":
        mmwrite(path, Q)
    elif fmt == "ew":
        rows, cols = np.nonzero(Q)
        path.write_text(
            f"3 {len(rows)}\n" + "".join(f"{i + 1} {j + 1} {Q[i, j]}\n" for i, j in zip(rows, cols))
        )
    else:
        path.write_text("".join(qubo_to_qplib_str(Q, 0, True, "test")))
    problem = readers[fmt](str(path)).read()
    assert problem.objective_scale == 2
    for x in assignments(len(Q)):
        assert x @ problem.Q @ x == pytest.approx(x @ Q @ x)


@pytest.mark.parametrize("value", [0.25, 0.1, np.nan, np.inf])
@pytest.mark.parametrize("fmt", ["qubo", "dense", "sparse"])
def test_objective_still_invalid_after_doubling(tmp_path, value, fmt):
    Q = np.diag([value, -3, 2])
    with pytest.raises(ValueError, match="integer|finite"):
        if fmt == "qubo":
            ProblemQubo(Q, 0, "bad", True)
        else:
            path = tmp_path / "bad.json"
            write_qbo(path, Q, 0, fmt)
            reader = BQPFromQBODense if fmt == "dense" else BQPFromQBOSparse
            reader(str(path)).read()


@pytest.mark.parametrize("fmt", ["qubo-min", "qubo-max", "dense", "sparse"])
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("optimize", [False, True])
def test_mpi_reports_original_objective(tmp_path, fmt, scale, optimize):
    Q = np.array([[1, 2, 0], [0, -3, 1], [0, 0, 2]])
    if scale == 1:
        Q *= 4  # Integer symmetry, with a nontrivial GCD to exercise optimization.
    offset = 5
    path = tmp_path / "input.json"
    output = tmp_path / "output.json"
    estimate = tmp_path / "estimate.json"
    estimate.write_text(json.dumps({"initial_estimate": [0, 1, 0]}))
    qubo = fmt.startswith("qubo")
    if qubo:
        path.write_text(json.dumps(qubo_to_biqbin_representation(Q, offset, fmt == "qubo-min")))
        script, flags = "biqbin_qubo.py", []
    else:
        write_qbo(path, Q, offset, fmt)
        script, flags = "biqbin_bqp.py", ["--format", fmt]
    if optimize:
        flags.append("--optimize")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    command = [
        "timeout",
        "--kill-after=3s",
        "25s",
        shutil.which("mpiexec") or "mpiexec",
        "-n",
        "3",
        sys.executable,
        script,
        str(path),
        "-o",
        str(output),
        "--solution",
        str(estimate),
        *flags,
    ]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=35)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    saved = json.loads(output.read_text())
    parameters = saved["meta_data"]["parameters"]
    assert parameters["objective_scale"] == scale
    assert "gcd" in parameters
    result = saved["qubo" if qubo else "bqp"]
    x = np.array(result["x"])
    assert np.all((x == 0) | (x == 1))
    candidates = [x for x in assignments(len(Q)) if qubo or sum(x) == 1]
    values = [x @ Q @ x + offset for x in candidates]
    expected = max(values) if fmt == "qubo-max" else min(values)
    assert result["computed_val"] == pytest.approx(expected)
    assert result["computed_val"] == pytest.approx(x @ Q @ x + offset)
    assert result["offset"] == offset
    if not qubo:
        assert result["feasible_solution"]
        assert sum(x) == 1


@pytest.mark.parametrize("fmt", ["qubo", "dense", "sparse"])
def test_mpi_rejects_objective_still_fractional_after_doubling(tmp_path, fmt):
    Q = np.diag([0.25, -3, 2])
    path = tmp_path / "invalid.json"
    output = tmp_path / "output.json"
    if fmt == "qubo":
        # Bypass the validating writer to exercise rejection by the CLI reader.
        from biqbin.utils import to_sparse

        path.write_text(json.dumps({"qubo": to_sparse(Q)}))
        script, flags = "biqbin_qubo.py", []
    else:
        write_qbo(path, Q, 0, fmt)
        script, flags = "biqbin_bqp.py", ["--format", fmt]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    command = [
        "timeout",
        "--kill-after=3s",
        "25s",
        shutil.which("mpiexec") or "mpiexec",
        "-n",
        "3",
        sys.executable,
        script,
        str(path),
        "-o",
        str(output),
        *flags,
    ]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=35)
    assert completed.returncode not in (0, 124, 137), completed.stdout + completed.stderr
    assert "need to be integers" in completed.stderr
    assert not output.exists()
