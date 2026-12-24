"""Tests of the pipeline components on their own (no MPI).

Covers ``register_arguments`` and ``from_args`` of each component, ``solve`` and ``compute`` of
the solvers, and ``write_from_args`` of the writers.
"""

import argparse
import inspect
import json
from argparse import SUPPRESS, ArgumentParser, Namespace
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


def new_parser(*components):
    parser = ArgumentParser(prog="test")
    for component in components:
        component.register_arguments(parser)
    return parser


def actions_of(parser):
    """Registered actions keyed by dest, without ``-h``."""
    return {a.dest: a for a in parser._actions if not isinstance(a, argparse._HelpAction)}


def parse(argv, *components):
    return new_parser(*components).parse_args(argv)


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
    parser = new_parser(MaxCutFromJson)
    actions = actions_of(parser)
    assert set(actions) == {"problem_instance"}
    ours = actions["problem_instance"]
    assert ours.option_strings == []
    assert parse(["x.json"], MaxCutFromJson).problem_instance == "x.json"
    with pytest.raises(SystemExit):
        parse([], MaxCutFromJson)


def test_problem_registers_optimize():
    actions = actions_of(new_parser(ProblemMaxCut))
    assert set(actions) == {"optimize"}
    assert actions["optimize"].option_strings == ["-O", "--optimize"]
    assert parse([], ProblemMaxCut).optimize is False
    assert parse(["-O"], ProblemMaxCut).optimize is True


def test_solver_registers_its_options():
    parser = new_parser(MaxCutSolver)
    actions = actions_of(parser)
    # The hidden alias writes into collect_root_data, so it is a second action with that dest.
    assert set(actions) == {"solution", "collect_root_data", "params", "time"}
    assert actions["solution"].option_strings == ["-s", "--solution"]
    assert actions["params"].option_strings == ["-p", "--params"]
    assert actions["time"].option_strings == ["-t", "--time"]
    assert actions["time"].default == "0"
    visible = [a for a in parser._actions if a.dest == "collect_root_data" and a.help != SUPPRESS]
    assert len(visible) == 1
    assert visible[0].option_strings == ["-c", "--collect-root-data"]


def test_solver_time_option_parses():
    assert parse([], MaxCutSolver).time == 0
    assert parse(["-t", "1:30"], MaxCutSolver).time == 90
    assert parse(["--time", "0-02"], MaxCutSolver).time == 7200
    with pytest.raises(SystemExit):
        parse(["-t", "1:2:3:4"], MaxCutSolver)


def test_writer_registers_its_options():
    actions = actions_of(new_parser(MaxCutSolutionToJson))
    assert set(actions) == {"overwrite", "output"}
    assert actions["overwrite"].option_strings == ["-w", "--overwrite"]
    assert actions["output"].option_strings == ["-o", "--output"]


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


def test_solver_from_args_rank0_without_initial_solution(rank):
    rank(0)
    args = parse(["-p", "pp", "-t", "1:30", "-c"], RecordingSolver)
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
    args = parse(["-p", "pp"], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p", sampler="S", num_reads=10)
    assert solver.kwargs["sampler"] == "S"
    assert solver.kwargs["num_reads"] == 10
    assert solver.kwargs["params"] == "pp"


@pytest.mark.parametrize("solver_class", [MaxCutSolver, QUBOSolver, BQPSolver])
def test_solver_from_args_kwargs_bind_to_real_constructor(rank, solver_class):
    """The keywords from_args passes must exist in the real __init__ (nothing is solved)."""
    rank(0)
    captured = {}

    class Capture(solver_class):
        def __init__(self, problem, **kwargs):
            captured["kwargs"] = kwargs

    args = parse(["-p", "pp", "-t", "1:30", "-c"], solver_class)
    Capture.from_args(args, "the-problem")
    assert set(captured["kwargs"]) == {
        "params",
        "time_limit",
        "initial_estimate",
        "collect_heuristic_root_data",
        "collect_sdp_bound_root_data",
    }
    inspect.signature(solver_class.__init__).bind(None, "the-problem", **captured["kwargs"])


# ----------------------------------------------------------------- solve() and compute()


def bare_solver(solver_class, problem):
    """A solver instance without MPI: only ``problem`` is needed by compute()."""
    solver = object.__new__(solver_class)
    for owner in ("MaxCutSolver", "QUBOSolver", "BQPSolver"):
        setattr(solver, f"_{owner}__problem", problem)
    return solver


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
    solver = bare_solver(solver_class, problem)
    assert solver.solve() is result
    solution = solver.compute()
    assert isinstance(solution, RecordingSolution)
    assert solution.result is result
    assert solution.problem is problem


@pytest.mark.parametrize("solver_class", [MaxCutSolver, QUBOSolver, BQPSolver])
def test_compute_returns_none_on_workers(monkeypatch, solver_class):
    monkeypatch.setattr(solver_class, "_run_solver", lambda self: None)
    monkeypatch.setattr(solver_class, "solution_class", RecordingSolution)
    solver = bare_solver(solver_class, object())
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
