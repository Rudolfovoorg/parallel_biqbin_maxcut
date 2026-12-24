"""Component-owned CLI arguments (no MPI): ``register_arguments`` and ``from_args``.

PR 1 of the runtime pipeline. The untouched ``biqbin.argparsers`` is the reference for option
strings, defaults, help texts and ``nargs``/``const``/``metavar``.
"""

import argparse
import dataclasses
import inspect
import json
import logging
import warnings
from argparse import SUPPRESS, ArgumentParser, Namespace
from types import SimpleNamespace

import numpy as np
import pytest

import biqbin.logging as biqbin_logging
from biqbin.argparsers import (
    ArgParserBase,
    ArgParserBQP,
    ArgParserDWaveHeuristic,
    ArgParserMaxCut,
    ArgParserQubo,
)
from biqbin.arguments import DeprecatedAlias
from biqbin.biqbin_base import BQPSolver, MaxCutSolver, QUBOSolver
from biqbin.data_parsers import (
    BQPFromBQPFile,
    BQPFromJson,
    BQPFromQBODense,
    BQPFromQBOSparse,
    BQPToJson,
    FromFile,
    MaxCutFromEdgeWeights,
    MaxCutFromJson,
    MaxCutFromMatrixMarket,
    MaxCutSolutionToJson,
    QuboFromEdgeWeights,
    QuboFromJson,
    QuboFromMatrixMarket,
    QuboFromQPLIB,
    QuboSolutionToJson,
    ToFile,
)
from biqbin.pipeline import PROBLEM_TYPES, Pipeline, parse_args, register_solver
from biqbin.problem import ProblemBQP, ProblemMaxCut, ProblemQubo
from biqbin.solution import SolutionBQP, SolutionMaxCut, SolutionQubo

# --------------------------------------------------------------------------- helpers


def new_parser(*components):
    parser = ArgumentParser(prog="test")
    for component in components:
        component.register_arguments(parser)
    return parser


def actions_of(parser):
    """Registered actions keyed by dest, without ``-h``."""
    return {a.dest: a for a in parser._actions if not isinstance(a, argparse._HelpAction)}


def reference_actions():
    """Actions of the untouched argparsers.py, keyed by dest."""
    return actions_of(ArgParserBase(prog="ref", description="ref"))


def assert_same_action(ours, ref):
    assert ours.option_strings == ref.option_strings
    assert ours.default == ref.default
    assert ours.nargs == ref.nargs
    assert ours.const == ref.const
    assert ours.metavar == ref.metavar
    assert ours.help == ref.help
    assert type(ours) is type(ref)


def parse(argv, *components):
    return new_parser(*components).parse_args(argv)


def recorded_warnings(func):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = func()
    return value, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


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


# ------------------------------------------------------- AC-3: time limit helper moved


def test_parse_time_limit_lives_in_arguments_module():  # AC-3
    from biqbin.arguments import parse_time_limit

    assert parse_time_limit("1:30") == 90


# ------------------------------------------------- AC-2: register_arguments per component


def test_reader_registers_positional_only():  # AC-2
    parser = new_parser(MaxCutFromJson)
    actions = actions_of(parser)
    assert set(actions) == {"problem_instance"}
    ref = reference_actions()["problem_instance"]
    ours = actions["problem_instance"]
    assert ours.option_strings == [] == ref.option_strings
    assert ours.help == ref.help
    assert ours.nargs == ref.nargs
    assert parse(["x.json"], MaxCutFromJson).problem_instance == "x.json"
    with pytest.raises(SystemExit):
        parse([], MaxCutFromJson)


def test_problem_registers_optimize():  # AC-2
    actions = actions_of(new_parser(ProblemMaxCut))
    assert set(actions) == {"optimize"}
    assert_same_action(actions["optimize"], reference_actions()["optimize"])
    assert actions["optimize"].option_strings == ["-O", "--optimize"]
    assert parse([], ProblemMaxCut).optimize is False
    assert parse(["-O"], ProblemMaxCut).optimize is True


@pytest.mark.parametrize("problem_class", [ProblemQubo, ProblemBQP])
def test_problem_subclasses_inherit_optimize(problem_class):  # AC-2
    assert set(actions_of(new_parser(problem_class))) == {"optimize"}


def test_solver_registers_its_options():  # AC-2
    parser = new_parser(MaxCutSolver)
    actions = actions_of(parser)
    # The hidden alias writes into collect_root_data, so it is a second action with that dest.
    assert set(actions) == {"solution", "collect_root_data", "params", "time"}
    ref = reference_actions()
    for dest in ("solution", "params"):
        assert_same_action(actions[dest], ref[dest])
    assert actions["solution"].option_strings == ["-s", "--solution"]
    assert actions["params"].option_strings == ["-p", "--params"]
    assert actions["time"].option_strings == ["-t", "--time"]
    assert actions["time"].default == ref["time"].default == "0"
    assert actions["time"].help == ref["time"].help
    visible = [a for a in parser._actions if a.dest == "collect_root_data" and a.help != SUPPRESS]
    assert len(visible) == 1
    assert_same_action(visible[0], ref["collect_root_data"])
    assert visible[0].option_strings == ["-c", "--collect-root-data"]


def test_solver_time_option_parses_like_reference():  # AC-2
    ref_type = reference_actions()["time"].type
    ours = actions_of(new_parser(MaxCutSolver))["time"].type
    for value in ("0", "30", "01:30", "1-02:03:04"):
        assert ours(value) == ref_type(value)
    assert parse([], MaxCutSolver).time == 0
    assert parse(["-t", "1:30"], MaxCutSolver).time == 90
    assert parse(["--time", "0-02"], MaxCutSolver).time == 7200
    with pytest.raises(SystemExit):
        parse(["-t", "1:2:3:4"], MaxCutSolver)


def test_solver_defaults():  # AC-2
    args = parse([], MaxCutSolver)
    assert (args.solution, args.params, args.time, args.collect_root_data) == (
        None,
        "params",
        0,
        False,
    )
    args = parse(["-s", "s.json", "-p", "my_params", "-c"], MaxCutSolver)
    assert (args.solution, args.params, args.collect_root_data) == ("s.json", "my_params", True)


def test_solution_registers_nothing():  # AC-2
    assert actions_of(new_parser(SolutionMaxCut)) == {}


def test_writer_registers_its_options():  # AC-2
    actions = actions_of(new_parser(MaxCutSolutionToJson))
    assert set(actions) == {"overwrite", "output"}
    ref = reference_actions()
    assert_same_action(actions["overwrite"], ref["overwrite"])
    assert_same_action(actions["output"], ref["output"])
    assert actions["overwrite"].option_strings == ["-w", "--overwrite"]
    assert actions["output"].option_strings == ["-o", "--output"]


@pytest.mark.parametrize("writer", [MaxCutSolutionToJson, QuboSolutionToJson, BQPToJson])
def test_every_writer_registers_the_same_options(writer):  # AC-2
    assert set(actions_of(new_parser(writer))) == {"overwrite", "output"}


def test_option_strings_match_reference_for_all_components():  # AC-2
    """Together the five components own exactly the options of the old base parser."""
    parser = new_parser(
        MaxCutFromJson, ProblemMaxCut, MaxCutSolver, SolutionMaxCut, MaxCutSolutionToJson
    )
    ours = {tuple(a.option_strings) for a in parser._actions if a.help != SUPPRESS}
    ref = {tuple(a.option_strings) for a in ArgParserMaxCut()._actions if a.help != SUPPRESS}
    # --log-dir, -v/--verbose and --format belong to the pipeline, not to a component.
    pipeline_owned = {("--log-dir",), ("-v", "--verbose"), ("--format",)}
    assert ours == ref - pipeline_owned


@pytest.mark.parametrize("parser_class", [ArgParserMaxCut, ArgParserQubo, ArgParserBQP])
def test_component_defaults_match_every_reference_parser(parser_class):  # AC-2
    ref = parser_class().parse_args(["inst.json"])
    ours = parse(
        ["inst.json"],
        MaxCutFromJson,
        ProblemMaxCut,
        MaxCutSolver,
        SolutionMaxCut,
        MaxCutSolutionToJson,
    )
    for dest, value in vars(ours).items():
        assert getattr(ref, dest) == value, dest


# ------------------------------------------------------- AC-4: --collect-heur-data alias


def test_collect_heur_data_alias_is_hidden_deprecated_action():  # AC-4
    aliases = [a for a in new_parser(MaxCutSolver)._actions if isinstance(a, DeprecatedAlias)]
    assert len(aliases) == 1
    alias = aliases[0]
    assert alias.option_strings == ["--collect-heur-data"]
    assert alias.dest == "collect_root_data"
    assert alias.nargs == 0
    assert alias.const is True
    assert alias.default is SUPPRESS
    assert alias.help == SUPPRESS


def test_collect_heur_data_alone_sets_collect_root_data():  # AC-4
    args, messages = recorded_warnings(lambda: parse(["--collect-heur-data"], MaxCutSolver))
    assert args.collect_root_data is True
    assert messages == [
        "[DEPRECATED] `--collect-heur-data` is deprecated, use `--collect-root-data` instead"
    ]
    assert not hasattr(args, "collect_heur_data")


@pytest.mark.parametrize(
    "argv",
    [
        ["-c", "--collect-heur-data"],
        ["--collect-heur-data", "-c"],
        ["--collect-root-data", "--collect-heur-data"],
        ["--collect-heur-data", "--collect-root-data"],
    ],
)
def test_collect_heur_data_with_c_in_both_orders(argv):  # AC-4
    args, messages = recorded_warnings(lambda: parse(argv, MaxCutSolver))
    assert args.collect_root_data is True
    assert len([m for m in messages if "[DEPRECATED]" in m]) == 1


def test_collect_root_data_is_false_without_either_flag():  # AC-4
    args, messages = recorded_warnings(lambda: parse([], MaxCutSolver))
    assert args.collect_root_data is False
    assert messages == []


def test_alias_does_not_reset_c_when_c_comes_first():  # AC-4
    # With a default=False alias registered after -c, the alias default would overwrite True.
    args, _ = recorded_warnings(lambda: parse(["-c"], MaxCutSolver))
    assert args.collect_root_data is True


def test_deprecated_alias_action_generic():  # AC-4
    parser = ArgumentParser()
    parser.add_argument("--new", action="store_true")
    parser.add_argument(
        "--old", action=DeprecatedAlias, dest="new", const=True, replacement="--new", help=SUPPRESS
    )
    args, messages = recorded_warnings(lambda: parser.parse_args([]))
    assert args.new is False
    assert messages == []
    args, messages = recorded_warnings(lambda: parser.parse_args(["--old"]))
    assert args.new is True
    assert messages == ["[DEPRECATED] `--old` is deprecated, use `--new` instead"]


# ----------------------------------------------------------------- AC-2: reader from_args


@pytest.mark.parametrize(
    "reader",
    [
        MaxCutFromJson,
        MaxCutFromMatrixMarket,
        MaxCutFromEdgeWeights,
        QuboFromJson,
        QuboFromMatrixMarket,
        QuboFromEdgeWeights,
        QuboFromQPLIB,
        BQPFromBQPFile,
        BQPFromJson,
        BQPFromQBODense,
        BQPFromQBOSparse,
    ],
)
def test_reader_from_args_builds_reader_from_problem_instance(reader):  # AC-2
    instance = reader.from_args(Namespace(problem_instance="some/path.txt"))
    assert type(instance) is reader
    assert instance.filename == "some/path.txt"


@pytest.mark.parametrize(
    ("reader", "problem_class"),
    [
        (MaxCutFromJson, ProblemMaxCut),
        (MaxCutFromMatrixMarket, ProblemMaxCut),
        (MaxCutFromEdgeWeights, ProblemMaxCut),
        (QuboFromJson, ProblemQubo),
        (QuboFromMatrixMarket, ProblemQubo),
        (QuboFromEdgeWeights, ProblemQubo),
        (QuboFromQPLIB, ProblemQubo),
        (BQPFromBQPFile, ProblemBQP),
        (BQPFromJson, ProblemBQP),
        (BQPFromQBODense, ProblemBQP),
        (BQPFromQBOSparse, ProblemBQP),
    ],
)
def test_reader_problem_class(reader, problem_class):  # AC-2
    assert reader.problem_class is problem_class
    assert FromFile.problem_class is ProblemMaxCut


# --------------------------------------------------------------- AC-2: problem from_args


class FakeReader(FromFile):
    def __init__(self, result, optimize_input=False):
        super().__init__("fake.json", optimize_input=optimize_input)
        self.result = result
        self.read_calls = []

    def read(self):
        self.read_calls.append(self.optimize_input)
        return self.result


@pytest.mark.parametrize("optimize", [True, False])
def test_problem_from_args_sets_optimize_before_read(optimize):  # AC-2
    problem = object.__new__(ProblemMaxCut)
    reader = FakeReader(problem, optimize_input=not optimize)
    result = ProblemMaxCut.from_args(Namespace(optimize=optimize), reader)
    assert result is problem
    assert reader.optimize_input is optimize
    assert reader.read_calls == [optimize]


def test_problem_from_args_accepts_subclass_instances():  # AC-2
    problem = object.__new__(ProblemQubo)
    reader = FakeReader(problem)
    assert ProblemMaxCut.from_args(Namespace(optimize=False), reader) is problem
    assert ProblemQubo.from_args(Namespace(optimize=False), reader) is problem


def test_problem_from_args_wrong_type_raises_type_error():  # AC-2
    reader = FakeReader(object.__new__(ProblemMaxCut))
    with pytest.raises(TypeError, match="returned ProblemMaxCut, expected ProblemQubo"):
        ProblemQubo.from_args(Namespace(optimize=False), reader)
    assert reader.read_calls == [False]


def test_problem_from_args_non_problem_raises_type_error():  # AC-2
    with pytest.raises(TypeError, match="expected ProblemBQP"):
        ProblemBQP.from_args(Namespace(optimize=False), FakeReader("not a problem"))


# ---------------------------------------------------------------- AC-2: solver from_args


@pytest.mark.parametrize("solver", [MaxCutSolver, QUBOSolver, BQPSolver], ids=lambda c: c.__name__)
def test_solver_registers_same_options_in_every_family(solver):  # AC-2
    assert set(actions_of(new_parser(solver))) == {
        "solution",
        "collect_root_data",
        "params",
        "time",
    }


def test_solver_from_args_rank0_without_initial_solution(rank):  # AC-2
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


def test_solver_from_args_defaults(rank):  # AC-2
    rank(0)
    solver = RecordingSolver.from_args(parse([], RecordingSolver), "p")
    assert solver.kwargs == {
        "params": "params",
        "time_limit": 0,
        "initial_estimate": None,
        "collect_heuristic_root_data": False,
        "collect_sdp_bound_root_data": False,
    }


def test_solver_from_args_rank0_loads_initial_estimate(rank, tmp_path):  # AC-2
    rank(0)
    path = tmp_path / "start.json"
    path.write_text(json.dumps({"initial_estimate": [1, 0, 1, 1]}))
    args = parse(["-s", str(path)], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p")
    estimate = solver.kwargs["initial_estimate"]
    assert isinstance(estimate, np.ndarray)
    assert estimate.tolist() == [1, 0, 1, 1]


def test_solver_from_args_worker_does_not_open_solution_file(rank, tmp_path):  # AC-2
    rank(1)
    missing = tmp_path / "does_not_exist.json"
    args = parse(["-s", str(missing)], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p")
    assert solver.kwargs["initial_estimate"] is None


def test_solver_from_args_rank0_missing_file_is_not_swallowed(rank, tmp_path):  # AC-2
    # PR 1 has no friendly message yet (PR 4); the OSError simply propagates on rank 0.
    rank(0)
    args = parse(["-s", str(tmp_path / "missing.json")], RecordingSolver)
    with pytest.raises(OSError):
        RecordingSolver.from_args(args, "p")


def test_solver_from_args_forwards_extra_kwargs(rank):  # AC-2
    rank(0)
    args = parse(["-p", "pp"], RecordingSolver)
    solver = RecordingSolver.from_args(args, "p", sampler="S", num_reads=10)
    assert solver.kwargs["sampler"] == "S"
    assert solver.kwargs["num_reads"] == 10
    assert solver.kwargs["params"] == "pp"


@pytest.mark.parametrize("solver_class", [MaxCutSolver, QUBOSolver, BQPSolver])
def test_solver_from_args_kwargs_bind_to_real_constructor(rank, solver_class):  # AC-2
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


def test_solver_from_args_uses_subclass(rank):  # AC-2
    rank(0)

    class Child(RecordingSolver):
        pass

    solver = Child.from_args(parse([], Child), "p")
    assert type(solver) is Child


# ----------------------------------------------------------- AC-2: solve() and compute()


def test_solution_class_class_vars():  # AC-2
    assert MaxCutSolver.solution_class is SolutionMaxCut
    assert QUBOSolver.solution_class is SolutionQubo
    assert BQPSolver.solution_class is SolutionBQP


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
def test_compute_wraps_solve_result_in_solution_class(monkeypatch, solver_class):  # AC-2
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
def test_compute_returns_none_on_workers(monkeypatch, solver_class):  # AC-2
    monkeypatch.setattr(solver_class, "_run_solver", lambda self: None)
    monkeypatch.setattr(solver_class, "solution_class", RecordingSolution)
    solver = bare_solver(solver_class, object())
    assert solver.solve() is None
    assert solver.compute() is None


# ---------------------------------------------------------- AC-2: solution from_args


def maxcut_result():
    return {"maxcut": {"computed_val": 3, "x": [1, 0]}, "meta_data": {"k": 1}}


def test_solution_from_args_builds_solution():  # AC-2
    problem = SimpleNamespace(optimize_mc_adj_matrix=False, gcd=1)
    result = maxcut_result()
    solution = SolutionMaxCut.from_args(Namespace(), result, problem)
    assert type(solution) is SolutionMaxCut
    assert solution.solution == {"computed_val": 3, "x": [1, 0]}
    assert solution.meta_data == {"k": 1}


def test_solution_from_args_uses_subclass():  # AC-2
    class Child(SolutionMaxCut):
        pass

    problem = SimpleNamespace(optimize_mc_adj_matrix=False, gcd=1)
    assert type(Child.from_args(Namespace(), maxcut_result(), problem)) is Child


# -------------------------------------------------------------------- AC-2: writers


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
def test_cli_write_options(writer, options):  # AC-2
    assert writer.cli_write_options == options
    assert ToFile.cli_write_options == {"with_metadata": True}


@pytest.mark.parametrize("writer", [MaxCutSolutionToJson, QuboSolutionToJson, BQPToJson])
def test_writer_from_args_wraps_solution(writer):  # AC-2
    solution = writer_solution()
    instance = writer.from_args(Namespace(), solution)
    assert type(instance) is writer
    assert instance.solution is solution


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
):  # AC-2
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


def test_write_from_args_explicit_output(tmp_path):  # AC-2
    args = Namespace(
        problem_instance=str(tmp_path / "inst.json"),
        output=str(tmp_path / "custom"),
        overwrite=False,
    )
    QuboSolutionToJson.from_args(args, writer_solution()).write_from_args(args)
    assert (tmp_path / "custom.json").exists()
    assert not (tmp_path / "inst.json.output.json").exists()


@pytest.mark.parametrize("output", ["", None])
def test_write_from_args_empty_output_means_default(tmp_path, output):  # AC-2
    args = Namespace(problem_instance=str(tmp_path / "inst.json"), output=output, overwrite=False)
    MaxCutSolutionToJson.from_args(args, writer_solution()).write_from_args(args)
    assert (tmp_path / "inst.json.output.json").exists()


def test_write_from_args_numbers_files_without_overwrite(tmp_path):  # AC-2
    target = tmp_path / "inst.json.output.json"
    target.write_text("original")
    args = Namespace(problem_instance=str(tmp_path / "inst.json"), output=None, overwrite=False)
    BQPToJson.from_args(args, writer_solution()).write_from_args(args)
    assert target.read_text() == "original"
    assert (tmp_path / "inst.json.output_1.json").exists()


def test_write_from_args_overwrite(tmp_path):  # AC-2
    target = tmp_path / "inst.json.output.json"
    target.write_text("original")
    args = Namespace(problem_instance=str(tmp_path / "inst.json"), output=None, overwrite=True)
    BQPToJson.from_args(args, writer_solution()).write_from_args(args)
    assert json.loads(target.read_text())["bqp"] == {"computed_val": 42}
    assert not (tmp_path / "inst.json.output_1.json").exists()


def test_write_from_args_with_parsed_arguments(tmp_path):  # AC-2
    out = tmp_path / "res.json"
    args = parse(
        [str(tmp_path / "inst.json"), "-o", str(out), "-w"], MaxCutFromJson, MaxCutSolutionToJson
    )
    MaxCutSolutionToJson.from_args(args, writer_solution()).write_from_args(args)
    assert json.loads(out.read_text())["maxcut"] == {"computed_val": 42}


# ============================================================ group 2: biqbin.pipeline

SCRIPTS = {"maxcut": "biqbin_maxcut.py", "qubo": "biqbin_qubo.py", "bqp": "biqbin_bqp.py"}
REFERENCE_PARSERS = {"maxcut": ArgParserMaxCut, "qubo": ArgParserQubo, "bqp": ArgParserBQP}


def pipeline_parse(problem, argv, **kwargs):
    """Call parse_args the way the problem's script will call it."""
    return parse_args(argv, prog=SCRIPTS[problem], problem=problem, **kwargs)


@pytest.fixture
def restore_biqbin_logger():
    """Undo the configure_logging call that both parsers make."""
    logger = biqbin_logging.logger
    handlers = logger.handlers[:]
    owned = biqbin_logging._configured_handlers[:]
    level, propagate = logger.level, logger.propagate
    yield
    for handler in logger.handlers[:]:
        if handler not in handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.handlers[:] = handlers
    biqbin_logging._configured_handlers[:] = owned
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture
def qubo_solvers(monkeypatch):
    """A private copy of the qubo solver registry; the real one is back after the test."""
    problem_type = PROBLEM_TYPES["qubo"]
    copy = dataclasses.replace(problem_type, solvers=dict(problem_type.solvers))
    monkeypatch.setitem(PROBLEM_TYPES, "qubo", copy)
    return copy.solvers


# ------------------------------------------------------------- AC-P1: parity with argparsers

SHORT_FLAGS = ["-s", "s.json", "-c", "-p", "p", "-w", "-O", "-o", "out", "-t", "1:30", "-v"]
PARITY_ROWS = [
    (problem, argv)
    for problem in SCRIPTS
    for argv in ([], SHORT_FLAGS, ["--log-dir"], ["--log-dir", "d"], ["-vv"])
] + [
    ("maxcut", ["--format", "MM"]),
    ("qubo", ["--format", "MM"]),
    ("bqp", ["--format", "DENSE"]),
    ("qubo", ["--format=qplib"]),
    ("bqp", ["-j"]),
    ("bqp", ["-j", "--format", "bqp"]),
]


@pytest.mark.parametrize(("problem", "argv"), PARITY_ROWS)
def test_parse_args_matches_reference_parser(restore_biqbin_logger, problem, argv):  # AC-P1
    argv = ["x.json", *argv]
    old, _ = recorded_warnings(lambda: REFERENCE_PARSERS[problem]().parse_args(argv))
    (pipeline, args), _ = recorded_warnings(lambda: pipeline_parse(problem, argv))
    for dest, value in vars(old).items():
        if dest == "collect_heur_data":
            continue
        if dest == "format":
            assert PROBLEM_TYPES[problem].readers[args.format] is value
        else:
            assert getattr(args, dest) == value, dest
    assert pipeline.reader is old.format


# ------------------------------------------ AC-P2: abbreviations and short-flag clusters


def test_format_abbreviation_selects_reader(restore_biqbin_logger):  # AC-P2
    pipeline, args = pipeline_parse("qubo", ["x.json", "--form", "qplib"])
    assert pipeline.reader is QuboFromQPLIB
    assert args.format == "qplib"


@pytest.mark.parametrize("cluster", ["-jc", "-cj"])
def test_bqp_json_flag_in_short_cluster(restore_biqbin_logger, cluster):  # AC-P2
    (pipeline, args), messages = recorded_warnings(
        lambda: pipeline_parse("bqp", ["x.json", cluster])
    )
    assert pipeline.reader is BQPFromJson
    assert args.collect_root_data is True
    assert args.format == "json"
    assert messages == ["[DEPRECATED] `-j`, `--json` is deprecated, please use --format json"]


@pytest.mark.parametrize("problem", list(SCRIPTS))
def test_collect_heur_data_warns_once(restore_biqbin_logger, problem):  # AC-P2
    _, messages = recorded_warnings(
        lambda: pipeline_parse(problem, ["x.json", "--collect-heur-data"])
    )
    assert [m for m in messages if "[DEPRECATED]" in m] == [
        "[DEPRECATED] `--collect-heur-data` is deprecated, use `--collect-root-data` instead"
    ]


# --------------------------------------------------------- AC-P3: unknown reader name


def test_unknown_format_is_an_argparse_error(capsys):  # AC-P3
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("maxcut", ["x.json", "--format", "qplib"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "argument --format: invalid format: qplib, choose from ('json', 'mm', 'ew')" in err
    assert "mpirun [-n N] python3 biqbin_maxcut.py" in err


# ------------------------------------------------------ AC-P4: register_solver family rule


class OtherQuboSolver(QUBOSolver):
    pass


class OtherBQPSolver(BQPSolver):
    pass


class QuboSolverWithMaxCutSolution(QUBOSolver):
    solution_class = SolutionMaxCut


@pytest.mark.parametrize(
    ("problem", "name", "solver", "message"),
    [
        ("tsp", "mine", QUBOSolver, "'tsp'"),
        ("qubo", "default", OtherQuboSolver, "already bound"),
        ("qubo", "mine", OtherBQPSolver, "QUBOSolver"),
        ("qubo", "mine", QuboSolverWithMaxCutSolution, "SolutionQubo"),
    ],
    ids=["unknown-problem", "name-taken", "wrong-family", "wrong-solution-class"],
)
def test_register_solver_rejects(qubo_solvers, problem, name, solver, message):  # AC-P4
    with pytest.raises(ValueError, match=message):
        register_solver(problem, name, solver)
    assert qubo_solvers == {"default": QUBOSolver}


def test_register_solver_same_class_twice(qubo_solvers):  # AC-P4
    register_solver("qubo", "other", OtherQuboSolver)
    register_solver("qubo", "other", OtherQuboSolver)
    assert qubo_solvers == {"default": QUBOSolver, "other": OtherQuboSolver}


# --------------------------------------------------------- AC-P5: missing base option


class NoSuperSolver(QUBOSolver):
    @classmethod
    def register_arguments(cls, parser):
        parser.add_argument("--extra")


def test_solver_without_super_options_is_an_argparse_error(qubo_solvers, capsys):  # AC-P5
    qubo_solvers["no-super"] = NoSuperSolver
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json"], solver="no-super")
    assert exit_info.value.code == 2
    assert (
        "component NoSuperSolver did not register 'params'; call super().register_arguments(parser)"
        in capsys.readouterr().err
    )


# ------------------------------------------------------ AC-P6: no side effects while parsing


def test_parse_args_makes_no_mpi_call_and_no_file(
    monkeypatch, tmp_path, restore_biqbin_logger
):  # AC-P6
    def no_mpi():
        raise AssertionError("parse_args must not call MPI")

    for target in ("biqbin.pipeline.init", "biqbin.pipeline.get_rank"):
        monkeypatch.setattr(target, no_mpi)
    monkeypatch.setattr("biqbin.biqbin_base.get_rank", no_mpi)
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    root_state = (root.handlers[:], root.level)

    pipeline_parse("qubo", ["x.json", "-vv", "--log-dir"])

    logger = logging.getLogger("biqbin")
    assert logger.level == logging.DEBUG
    assert not any(isinstance(h, logging.FileHandler) for h in logger.handlers)
    assert (root.handlers, root.level) == root_state
    assert not (tmp_path / "x.logs").exists()


# ------------------------------------------------------- AC-P7: run order and rank split

RUN_ORDER = [
    "init",
    "rank logging",
    "reader",
    "problem",
    "solver",
    "solve",
    "solution",
    "print",
    "writer",
    "write",
]


def recording_pipeline(calls, result):
    """A Pipeline of fake components that append their stage to ``calls``."""

    class Problem:
        @classmethod
        def from_args(cls, args, reader):
            calls.append("problem")
            return cls()

    class Reader:
        problem_class = Problem

        @classmethod
        def from_args(cls, args):
            calls.append("reader")
            return cls()

    class Solution:
        @classmethod
        def from_args(cls, args, result, problem):
            calls.append("solution")
            return cls()

        def print_computed_solution(self, verbose):
            calls.append("print")

    class Solver:
        solution_class = Solution

        @classmethod
        def from_args(cls, args, problem):
            calls.append("solver")
            return cls()

        def solve(self):
            calls.append("solve")
            return result

    class Writer:
        @classmethod
        def from_args(cls, args, solution):
            calls.append("writer")
            return cls()

        def write_from_args(self, args):
            calls.append("write")

    return Pipeline(PROBLEM_TYPES["qubo"], Reader, Solver, Writer)


@pytest.fixture
def run_calls(monkeypatch):
    calls = []
    monkeypatch.setattr("biqbin.pipeline.init", lambda: calls.append("init"))
    monkeypatch.setattr(
        "biqbin.pipeline.configure_rank_logging",
        lambda directory, rank: calls.append("rank logging"),
    )
    return calls


@pytest.mark.parametrize(
    ("rank", "result", "expected"),
    [(0, {"maxcut": {}}, RUN_ORDER), (1, None, RUN_ORDER[: RUN_ORDER.index("solve") + 1])],
)
def test_run_calls_stages_in_order(monkeypatch, run_calls, rank, result, expected):  # AC-P7
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: rank)
    args = Namespace(log_dir=None, verbose=0)
    assert recording_pipeline(run_calls, result).run(args) == 0
    assert run_calls == expected


def test_run_without_result_on_rank0_raises(monkeypatch, run_calls):  # AC-P7
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: 0)
    with pytest.raises(ValueError, match="not found"):
        recording_pipeline(run_calls, None).run(Namespace(log_dir=None, verbose=0))


# ============================================================ group 3: scripts on the pipeline

DEBUG_WARNING = "[DEPRECATED] `-d/--debug` is deprecated, use `-vv` instead"
INFO_WARNING = "[DEPRECATED] `-i/--info` is deprecated, use `-v` instead"


@pytest.fixture
def dwave_solver(qubo_solvers):
    """Register the heuristic script's solver the way its main block does."""
    pytest.importorskip("dwave.samplers")
    from biqbin_heuristic import QuboDwaveSampler

    register_solver("qubo", "dwave-sa", QuboDwaveSampler)


def heuristic_parse(argv, **kwargs):
    return parse_args(argv, prog="biqbin_heuristic.py", problem="qubo", solver="dwave-sa", **kwargs)


# ------------------------------------------ AC-S1: heuristic parity and deprecated verbosity


@pytest.mark.parametrize(
    ("flags", "deprecations"),
    [
        ([], []),
        (["-d"], [DEBUG_WARNING]),
        (["-i", "-v"], [INFO_WARNING]),
        (["-vv", "-i"], [INFO_WARNING]),
        (["-d", "-i"], [DEBUG_WARNING, INFO_WARNING]),
    ],
)
def test_heuristic_matches_reference_parser(
    restore_biqbin_logger, dwave_solver, flags, deprecations
):  # AC-S1
    argv = ["x.json", *flags]
    old, _ = recorded_warnings(lambda: ArgParserDWaveHeuristic().parse_args(argv))
    (_, args), messages = recorded_warnings(lambda: heuristic_parse(argv))
    for dest, value in vars(old).items():
        if dest in ("collect_heur_data", "debug", "info"):
            continue
        if dest == "format":
            assert PROBLEM_TYPES["qubo"].readers[args.format] is value
        else:
            assert getattr(args, dest) == value, dest
    assert sorted(messages) == deprecations


# ----------------------------------------------------------------- AC-S2: heuristic help


def test_heuristic_help(dwave_solver, capsys):  # AC-S2
    description = "Biqbin QUBO solver with DWave heuristic"
    with pytest.raises(SystemExit) as exit_info:
        heuristic_parse(["-h"], description=description)
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "mpirun [-n N] python3 biqbin_heuristic.py" in out
    assert description in out
    assert "solver (QuboDwaveSampler)" in out
    assert "--debug" not in out
    assert "--info" not in out


# ------------------------------------------------ AC-S3: a short cluster that ends in h


def test_help_in_short_cluster(capsys):  # AC-S3
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("maxcut", ["x.json", "-vh"])
    assert exit_info.value.code == 0
    assert "mpirun [-n N] python3 biqbin_maxcut.py" in capsys.readouterr().out


# ============================================================ group 4: abort on setup errors


@pytest.mark.parametrize(
    ("component", "rank", "error"),
    [("reader", 1, ValueError("boom")), ("solver", 0, SystemExit("boom"))],
)
def test_run_setup_error_reports_and_aborts(
    monkeypatch, run_calls, capsys, component, rank, error
):  # AC-E1
    def fail(*args):
        raise error

    aborts = []
    pipeline = recording_pipeline(run_calls, None)
    monkeypatch.setattr(getattr(pipeline, component), "from_args", fail)
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: rank)
    monkeypatch.setattr(
        "biqbin.pipeline.abort_mpi", lambda code: aborts.append((code, capsys.readouterr().err))
    )

    with pytest.raises(type(error)) as raised:
        pipeline.run(Namespace(log_dir=None, verbose=0))

    assert raised.value is error
    assert [code for code, _ in aborts] == [10]
    stderr = aborts[0][1]
    assert f"BiqBin rank {rank}: {type(error).__name__}: boom" in stderr
    assert "Traceback" in stderr
    assert "solve" not in run_calls


@pytest.mark.parametrize("content", ["not json", "{}", "[1, 0]"])
def test_solver_from_args_bad_solution_content_names_the_file(rank, tmp_path, content):  # AC-E2
    rank(0)
    path = tmp_path / "start.json"
    path.write_text(content)
    args = parse(["-s", str(path)], RecordingSolver)
    with pytest.raises(ValueError) as raised:
        RecordingSolver.from_args(args, "p")
    assert "cannot read initial solution" in str(raised.value)
    assert str(path) in str(raised.value)


# ============================================================ group 5: component selection


@pytest.mark.parametrize(
    ("problem", "option", "value", "messages"),
    [
        (
            "qubo",
            "--solver",
            "no_such_module:X",
            ["cannot import 'no_such_module:X'", "ModuleNotFoundError"],
        ),
        ("qubo", "--solver", "biqbin:BQPSolver", ["expected a QUBOSolver subclass"]),
        ("maxcut", "--format", "biqbin:QuboFromJson", ["ProblemQubo"]),
        ("qubo", "--writer", "biqbin:QUBOSolver", ["ToFile"]),
    ],
    ids=["import-error", "solver-family", "reader-family", "wrong-base"],
)
def test_wrong_component_is_an_argparse_error(capsys, problem, option, value, messages):  # AC-C2
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse(problem, ["x.json", option, value])
    assert exit_info.value.code == 2
    _, found, message = capsys.readouterr().err.partition(f"argument {option}: ")
    assert found
    for text in messages:
        assert text in message


class FormaSolver(QUBOSolver):
    """Its option is spelled like an abbreviation of ``--format``."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.add_argument("--forma")


def test_plugin_option_that_changes_a_selector_is_an_error(qubo_solvers, capsys):  # AC-C3
    register_solver("qubo", "forma", FormaSolver)
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--solver", "forma", "--forma", "qplib"])
    assert exit_info.value.code == 2
    assert "option --format was parsed differently" in capsys.readouterr().err


def general_parse(argv):
    """Call parse_args the way ``python -m biqbin`` does."""
    return parse_args(argv, prog="biqbin", problem=None, command="-m biqbin")


def test_general_command_requires_problem(capsys):  # AC-C4
    with pytest.raises(SystemExit) as exit_info:
        general_parse(["x.json"])
    assert exit_info.value.code == 2
    assert "the following arguments are required: --problem" in capsys.readouterr().err


def test_general_command_help_without_problem(capsys):  # AC-C4
    with pytest.raises(SystemExit) as exit_info:
        general_parse(["-h"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    usage = "mpirun [-n N] python3 -m biqbin --problem PROBLEM problem_instance [options]"
    for text in ("maxcut", "qubo", "bqp", usage):
        assert text in out


def test_general_command_uses_default_reader_of_problem(restore_biqbin_logger):  # AC-C4
    pipeline, args = general_parse(["--problem", "bqp", "x.data"])
    assert pipeline.reader is BQPFromBQPFile
    assert args.format == "bqp"


# ============================================================ group 6: config file

RUN_CONFIG = """
[pipeline]
verbose = 1
log-dir = true
[problem]
optimize = true
[solver]
time = 90
[writer]
output = "cfg.json"
overwrite = true
"""


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            [],
            {
                "verbose": 1,
                "log_dir": "x.logs",
                "optimize": True,
                "time": 5400,
                "output": "cfg.json",
                "overwrite": True,
                "params": "params",
            },
        ),
        (
            ["-v", "-t", "1:30", "-o", "cli.json", "--no-overwrite"],
            {
                "verbose": 2,
                "optimize": True,
                "time": 90,
                "output": "cli.json",
                "overwrite": False,
            },
        ),
    ],
    ids=["config", "command-line"],
)
def test_config_is_between_defaults_and_command_line(
    restore_biqbin_logger, tmp_path, argv, expected
):  # AC-F2
    config = tmp_path / "run.toml"
    config.write_text(RUN_CONFIG)
    _, args = pipeline_parse("qubo", ["x.json", "--config", str(config), *argv])
    assert {dest: getattr(args, dest) for dest in expected} == expected


def test_selector_on_command_line_beats_config(restore_biqbin_logger, tmp_path):  # AC-F3
    config = tmp_path / "run.toml"
    config.write_text('[pipeline]\nformat = "qplib"\n')
    pipeline, args = pipeline_parse("qubo", ["x.json", "--config", str(config), "--format", "mm"])
    assert pipeline.reader is QuboFromMatrixMarket
    assert args.format == "mm"


@pytest.mark.parametrize(
    ("content", "messages"),
    [
        ("[solvr]\ntime = 5", ["unknown table [solvr]"]),
        ("[writer]\ntime = 5", ["key 'time' belongs in [solver], not [writer]"]),
        ('[problem]\noptimize = "yes"', ["[problem] optimize must be true or false"]),
        ('[solver]\ntime = "1:2:3:4"', ["[solver] time: Invalid time format: 1:2:3:4"]),
        ('[pipeline]\nproblem = "bqp"', ["[pipeline] problem = 'bqp'", "'qubo'"]),
    ],
    ids=["unknown-table", "wrong-section", "not-a-boolean", "bad-value", "other-problem"],
)
def test_config_mistake_is_an_argparse_error(capsys, tmp_path, content, messages):  # AC-F4
    config = tmp_path / "run.toml"
    config.write_text(content)
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--config", str(config)])
    assert exit_info.value.code == 2
    _, found, message = capsys.readouterr().err.partition(f"config file '{config}'")
    assert found
    for text in messages:
        assert text in message
