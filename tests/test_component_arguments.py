"""Tests of the pipeline components on their own (no MPI).

Covers ``register_arguments`` and ``from_args`` of each component, ``solve`` and ``compute`` of
the solvers, and ``write_from_args`` of the writers.
"""

import json
from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from biqbin.biqbin_base import BQPSolver, MaxCutSolver, QUBOSolver
from biqbin.data_parsers import (
    BQPToJson,
    FromFile,
    MaxCutFromJson,
    MaxCutSolutionToJson,
    QuboSolutionToJson,
    ToFile,
)
from biqbin.problem import ProblemMaxCut, ProblemQubo
from biqbin.solution import SolutionMaxCut

# --------------------------------------------------------------------------- helpers


def parse(argv, component):
    """Parse ``argv`` with a parser that has only the options of ``component``."""
    parser = ArgumentParser(prog="test")
    component.register_arguments(parser)
    return parser.parse_args(argv)


class RecordingSolver(MaxCutSolver):
    """Captures the keyword arguments from_args passes to the constructor."""

    def __init__(self, problem, **kwargs):
        self.problem_arg = problem
        self.kwargs = kwargs


@pytest.fixture
def rank(monkeypatch):
    def set_rank(value):
        monkeypatch.setattr("biqbin.biqbin_base.get_rank", lambda: value)

    return set_rank


# ------------------------------------------------------- register_arguments per component


def test_reader_registers_positional_only():
    assert vars(parse(["x.json"], MaxCutFromJson)) == {"problem_instance": "x.json"}
    with pytest.raises(SystemExit):
        parse([], MaxCutFromJson)


@pytest.mark.parametrize(
    ("component", "short", "long", "expected"),
    [
        (ProblemMaxCut, ["-O"], ["--optimize"], {"optimize": True}),
        (
            MaxCutSolver,
            ["-s", "s", "-c", "-t", "1"],
            ["--solution", "s", "--collect-root-data", "--time", "1"],
            {"solution": "s", "collect_root_data": True, "params": "params", "time": 60},
        ),
        (
            MaxCutSolutionToJson,
            ["-w", "-o", "o"],
            ["--overwrite", "--output", "o"],
            {"overwrite": True, "output": "o"},
        ),
    ],
)
def test_component_options(component, short, long, expected):
    assert vars(parse(short, component)) == expected
    assert vars(parse(long, component)) == expected


def test_solver_time_option_parses():
    assert parse([], MaxCutSolver).time == 0
    assert parse(["-t", "1:30"], MaxCutSolver).time == 90
    assert parse(["--time", "0-02"], MaxCutSolver).time == 7200
    with pytest.raises(SystemExit):
        parse(["-t", "1:2:3:4"], MaxCutSolver)


# --------------------------------------------------------------------- problem from_args


class FakeReader(FromFile):
    def __init__(self, result, optimize_input=False):
        super().__init__("fake.json", optimize_input=optimize_input)
        self.result = result
        self.read_calls = []

    def read(self):
        self.read_calls.append(self.optimize_input)
        return self.result


@pytest.mark.parametrize("optimize", [True, False])
def test_problem_from_args_sets_optimize_before_read(optimize):
    problem = object.__new__(ProblemMaxCut)
    reader = FakeReader(problem, optimize_input=not optimize)
    result = ProblemMaxCut.from_args(Namespace(optimize=optimize), reader)
    assert result is problem
    assert reader.optimize_input is optimize
    assert reader.read_calls == [optimize]


def test_problem_from_args_accepts_subclass_instances():
    problem = object.__new__(ProblemQubo)
    reader = FakeReader(problem)
    assert ProblemMaxCut.from_args(Namespace(optimize=False), reader) is problem
    assert ProblemQubo.from_args(Namespace(optimize=False), reader) is problem


def test_problem_from_args_wrong_type_raises_type_error():
    reader = FakeReader(object.__new__(ProblemMaxCut))
    with pytest.raises(TypeError, match="returned ProblemMaxCut, expected ProblemQubo"):
        ProblemQubo.from_args(Namespace(optimize=False), reader)
    assert reader.read_calls == [False]


# ---------------------------------------------------------------------- solver from_args


def test_solver_from_args_passes_options_to_constructor(rank):
    rank(0)
    args = parse(["-t", "1:30", "-c"], RecordingSolver)
    args.params = "pp"  # set by the pipeline
    solver = RecordingSolver.from_args(args, "the-problem")
    assert type(solver) is RecordingSolver
    assert solver.problem_arg == "the-problem"
    assert solver.kwargs == {
        "params": "pp",
        "time_limit": 90,
        "initial_estimate": None,
        "collect_heuristic_root_data": True,
        "collect_sdp_bound_root_data": True,
    }


def test_solver_from_args_defaults(rank):
    rank(0)
    solver = RecordingSolver.from_args(parse([], RecordingSolver), "p")
    assert solver.kwargs == {
        "params": "params",
        "time_limit": 0,
        "initial_estimate": None,
        "collect_heuristic_root_data": False,
        "collect_sdp_bound_root_data": False,
    }


def test_solver_from_args_rank0_loads_initial_estimate(rank, tmp_path):
    rank(0)
    path = tmp_path / "start.json"
    path.write_text(json.dumps({"initial_estimate": [1, 0, 1, 1]}))
    args = parse(["-s", str(path)], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p")
    estimate = solver.kwargs["initial_estimate"]
    assert isinstance(estimate, np.ndarray)
    assert estimate.tolist() == [1, 0, 1, 1]


@pytest.mark.parametrize("content", ["not json", "{}", "[1, 0]"])
def test_solver_from_args_bad_solution_content_names_the_file(rank, tmp_path, content):
    rank(0)
    path = tmp_path / "start.json"
    path.write_text(content)
    args = parse(["-s", str(path)], RecordingSolver)
    with pytest.raises(ValueError) as raised:
        RecordingSolver.from_args(args, "p")
    assert "cannot read initial solution" in str(raised.value)
    assert str(path) in str(raised.value)


def test_solver_from_args_worker_does_not_open_solution_file(rank, tmp_path):
    rank(1)
    missing = tmp_path / "does_not_exist.json"
    args = parse(["-s", str(missing)], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p")
    assert solver.kwargs["initial_estimate"] is None


def test_solver_from_args_forwards_extra_kwargs(rank):
    rank(0)
    args = parse([], RecordingSolver)
    args.params = "pp"  # set by the pipeline
    solver = RecordingSolver.from_args(args, "p", sampler="S", num_reads=10)
    assert solver.kwargs["sampler"] == "S"
    assert solver.kwargs["num_reads"] == 10
    assert solver.kwargs["params"] == "pp"


# ----------------------------------------------------------------- solve() and compute()

# These tests create the solver with object.__new__ because its constructor needs MPI.


class RecordingSolution:
    def __init__(self, result, problem):
        self.result = result
        self.problem = problem


@pytest.mark.parametrize("solver_class", [MaxCutSolver, QUBOSolver, BQPSolver])
def test_compute_wraps_solve_result_in_solution_class(monkeypatch, solver_class):
    result = {"maxcut": {}, "meta_data": {}}
    problem = object()
    monkeypatch.setattr(solver_class, "_run_solver", lambda self: result)
    monkeypatch.setattr(solver_class, "solution_class", RecordingSolution)
    monkeypatch.setattr(solver_class, "problem", problem)
    solver = object.__new__(solver_class)
    assert solver.solve() is result
    solution = solver.compute()
    assert isinstance(solution, RecordingSolution)
    assert solution.result is result
    assert solution.problem is problem


@pytest.mark.parametrize("solver_class", [MaxCutSolver, QUBOSolver, BQPSolver])
def test_compute_returns_none_on_workers(monkeypatch, solver_class):
    monkeypatch.setattr(solver_class, "_run_solver", lambda self: None)
    monkeypatch.setattr(solver_class, "solution_class", RecordingSolution)
    solver = object.__new__(solver_class)
    assert solver.solve() is None
    assert solver.compute() is None


# -------------------------------------------------------------------- solution from_args


def test_solution_from_args_builds_solution():
    problem = SimpleNamespace(optimize_mc_adj_matrix=False, gcd=1)
    result = {"maxcut": {"computed_val": 3, "x": [1, 0]}, "meta_data": {"k": 1}}
    solution = SolutionMaxCut.from_args(Namespace(), result, problem)
    assert type(solution) is SolutionMaxCut
    assert solution.solution == {"computed_val": 3, "x": [1, 0]}
    assert solution.meta_data == {"k": 1}


# ------------------------------------------------------------------------------- writers


def writer_solution():
    return SimpleNamespace(
        solution={"computed_val": 42},
        meta_data={"meta": 1},
        solution_maxcut={"mc": "qubo"},
        maxcut_solution={"mc": "bqp"},
    )


@pytest.mark.parametrize(
    ("writer", "options"),
    [
        (MaxCutSolutionToJson, {"with_metadata": True}),
        (QuboSolutionToJson, {"with_metadata": True, "with_maxcut_solution": True}),
        (BQPToJson, {"with_metadata": True, "with_maxcut_solution": True}),
    ],
)
def test_cli_write_options(writer, options):
    assert writer.cli_write_options == options
    assert ToFile.cli_write_options == {"with_metadata": True}


@pytest.mark.parametrize(
    ("writer", "section", "expected_keys", "maxcut_value"),
    [
        (MaxCutSolutionToJson, "maxcut", {"maxcut", "meta_data"}, {"computed_val": 42}),
        (QuboSolutionToJson, "qubo", {"qubo", "maxcut", "meta_data"}, {"mc": "qubo"}),
        (BQPToJson, "bqp", {"bqp", "maxcut", "meta_data"}, {"mc": "bqp"}),
    ],
)
def test_write_from_args_default_output_path(
    tmp_path, writer, section, expected_keys, maxcut_value
):
    instance_path = tmp_path / "inst.json"
    args = Namespace(problem_instance=str(instance_path), output=None, overwrite=False)
    writer.from_args(args, writer_solution()).write_from_args(args)
    out = tmp_path / "inst.json.output.json"
    assert out.exists()
    data = json.loads(out.read_text())
    assert set(data) == expected_keys
    assert data[section] == {"computed_val": 42}
    assert data["maxcut"] == maxcut_value
    assert data["meta_data"] == {"meta": 1}


def test_write_from_args_empty_output_means_default(tmp_path):
    args = Namespace(problem_instance=str(tmp_path / "inst.json"), output="", overwrite=False)
    MaxCutSolutionToJson.from_args(args, writer_solution()).write_from_args(args)
    assert (tmp_path / "inst.json.output.json").exists()
