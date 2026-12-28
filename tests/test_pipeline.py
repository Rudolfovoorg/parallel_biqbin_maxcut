"""Tests of ``biqbin.pipeline`` (no MPI): ``parse_args``, ``Pipeline.run`` and the config file.

The expected option strings, defaults and parsed values are literals, so a changed option fails
a test.
"""

import dataclasses
import logging
from argparse import Namespace

import pytest

import biqbin.logging as biqbin_logging
from biqbin.arguments import parse_time_limit
from biqbin.biqbin_base import BQPSolver, QUBOSolver
from biqbin.biqbin_module import default_parameters
from biqbin.config import load_parameters
from biqbin.data_parsers import (
    BQPFromBQPFile,
    BQPFromJson,
    BQPFromQBODense,
    BQPFromQBOSparse,
    MaxCutFromEdgeWeights,
    MaxCutFromJson,
    MaxCutFromMatrixMarket,
    QuboFromEdgeWeights,
    QuboFromJson,
    QuboFromMatrixMarket,
    QuboFromQPLIB,
    QuboSolutionToJson,
)
from biqbin.pipeline import PROBLEM_TYPES, Pipeline, main, parse_args, register_solver
from biqbin.solution import SolutionMaxCut

# --------------------------------------------------------------------------- helpers

SCRIPTS = {"maxcut": "biqbin_maxcut.py", "qubo": "biqbin_qubo.py", "bqp": "biqbin_bqp.py"}


def pipeline_parse(problem, argv, **kwargs):
    """Call parse_args the way the problem's script calls it."""
    return parse_args(argv, prog=SCRIPTS[problem], problem=problem, **kwargs)


def heuristic_parse(argv, **kwargs):
    return parse_args(argv, prog="biqbin_heuristic.py", problem="qubo", solver="dwave-sa", **kwargs)


def general_parse(argv):
    """Call parse_args the way ``python -m biqbin`` does."""
    return parse_args(argv, prog="biqbin")


@pytest.fixture(autouse=True)
def restore_biqbin_logger():
    """Undo the configure_logging call that parse_args makes."""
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


@pytest.fixture
def dwave_solver(qubo_solvers):
    """Register the heuristic script's solver the way its main block does."""
    pytest.importorskip("dwave.samplers")
    from biqbin_heuristic import QuboDwaveSampler

    register_solver("qubo", "dwave-sa", QuboDwaveSampler)


# ----------------------------------------------------------- defaults and parsed values

CLI_DEFAULTS = {
    "problem_instance": "x.json",
    "optimize": False,
    "params": "params",
    "time": 0,
    "solution": None,
    "collect_root_data": False,
    "output": None,
    "overwrite": False,
    "verbose": 0,
    "log_dir": None,
    "config": None,
    "writer": "json",
}


@pytest.mark.parametrize(
    ("cli", "selected"),
    [
        ("maxcut", {"format": "json", "solver": "default"}),
        ("bqp", {"format": "bqp", "solver": "default", "json": False}),
        ("heuristic", {"format": "json", "solver": "dwave-sa"}),
    ],
)
def test_cli_defaults(dwave_solver, cli, selected):
    argv = ["x.json"]
    _, args = heuristic_parse(argv) if cli == "heuristic" else pipeline_parse(cli, argv)
    assert vars(args) == {**CLI_DEFAULTS, **selected}


@pytest.mark.filterwarnings("ignore::UserWarning")  # -j is deprecated
@pytest.mark.parametrize(
    ("problem", "argv", "reader", "changed"),
    [
        (
            "bqp",
            ["-s", "s.json", "-c", "-p", "p", "-w", "-O", "-o", "out", "-t", "1:30", "-v"]
            + ["--log-dir", "d", "-j", "--format", "bqp"],
            BQPFromJson,
            {
                "solution": "s.json",
                "collect_root_data": True,
                "params": "p",
                "overwrite": True,
                "optimize": True,
                "output": "out",
                "time": 90,
                "verbose": 1,
                "log_dir": "d",
                "json": True,
                "format": "json",
            },
        ),
        (
            "maxcut",
            ["--log-dir", "--format", "MM", "-vv"],
            MaxCutFromMatrixMarket,
            {"log_dir": "x.logs", "format": "mm", "verbose": 2},
        ),
    ],
    ids=["bqp", "maxcut"],
)
def test_cli_options_reach_their_dest(problem, argv, reader, changed):
    pipeline, args = pipeline_parse(problem, ["x.json", *argv])
    assert vars(args) == {**CLI_DEFAULTS, "solver": "default", **changed}
    assert pipeline.reader is reader


def test_parse_args_makes_no_mpi_call_and_no_file(monkeypatch, tmp_path):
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


# ------------------------------------------------------------------------ deprecated options


@pytest.mark.parametrize("cluster", ["-jc", "-cj"])
def test_bqp_json_flag_in_short_cluster(cluster):
    with pytest.warns(UserWarning) as caught:
        pipeline, args = pipeline_parse("bqp", ["x.json", cluster])
    assert pipeline.reader is BQPFromJson
    assert args.collect_root_data is True
    assert args.format == "json"
    assert [str(w.message) for w in caught] == [
        "[DEPRECATED] `-j`, `--json` is deprecated, please use --format json"
    ]


@pytest.mark.parametrize("problem", list(SCRIPTS))
def test_collect_heur_data_warns_once(problem):
    with pytest.warns(UserWarning) as caught:
        _, args = pipeline_parse(problem, ["x.json", "--collect-heur-data"])
    assert args.collect_root_data is True
    assert [str(w.message) for w in caught] == [
        "[DEPRECATED] `--collect-heur-data` is deprecated, use `--collect-root-data` instead"
    ]


DEBUG_WARNING = "[DEPRECATED] `-d/--debug` is deprecated, use `-vv` instead"
INFO_WARNING = "[DEPRECATED] `-i/--info` is deprecated, use `-v` instead"


@pytest.mark.parametrize(
    ("flags", "verbose", "deprecations"),
    [
        (["-i"], 1, [INFO_WARNING]),
        (["-vv", "-i"], 2, [INFO_WARNING]),
        (["-d", "-i"], 2, [DEBUG_WARNING, INFO_WARNING]),
    ],
)
def test_heuristic_deprecated_verbosity(dwave_solver, flags, verbose, deprecations):
    with pytest.warns(UserWarning) as caught:
        _, args = heuristic_parse(["x.json", *flags])
    assert args.verbose == verbose
    assert [str(w.message) for w in caught] == deprecations


# -------------------------------------------------------------------------------------- help


def test_heuristic_help(dwave_solver, capsys):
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
    assert "--collect-heur-data" not in out


def test_help_in_short_cluster(capsys):
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("maxcut", ["x.json", "-vh"])
    assert exit_info.value.code == 0
    assert "mpirun [-n N] python3 biqbin_maxcut.py" in capsys.readouterr().out


# --------------------------------------------------- component selection and register_solver


@pytest.mark.parametrize(
    ("problem", "name", "reader"),
    [
        ("maxcut", "json", MaxCutFromJson),
        ("maxcut", "mm", MaxCutFromMatrixMarket),
        ("maxcut", "ew", MaxCutFromEdgeWeights),
        ("qubo", "json", QuboFromJson),
        ("qubo", "mm", QuboFromMatrixMarket),
        ("qubo", "ew", QuboFromEdgeWeights),
        ("qubo", "qplib", QuboFromQPLIB),
        ("bqp", "bqp", BQPFromBQPFile),
        ("bqp", "json", BQPFromJson),
        ("bqp", "dense", BQPFromQBODense),
        ("bqp", "sparse", BQPFromQBOSparse),
    ],
)
def test_format_selects_built_in_reader(problem, name, reader):
    pipeline, _ = pipeline_parse(problem, ["x.json", "--format", name])
    assert pipeline.reader is reader


def test_format_abbreviation_selects_reader():
    pipeline, args = pipeline_parse("qubo", ["x.json", "--form", "qplib"])
    assert pipeline.reader is QuboFromQPLIB
    assert args.format == "qplib"


class OwnReader(QuboFromJson):
    pass


class OwnWriter(QuboSolutionToJson):
    pass


def test_custom_reader_and_writer():
    argv = ["--format", f"{__name__}:OwnReader", "--writer", f"{__name__}:OwnWriter"]
    pipeline, _ = pipeline_parse("qubo", ["x.json", *argv])
    assert pipeline.reader is OwnReader
    assert pipeline.writer is OwnWriter


@pytest.mark.parametrize(
    ("problem", "option", "value", "messages"),
    [
        (
            "maxcut",
            "--format",
            "qplib",
            ["invalid format: qplib, choose from ('json', 'mm', 'ew')"],
        ),
        (
            "qubo",
            "--solver",
            "no_such_module:X",
            ["cannot import 'no_such_module:X'", "ModuleNotFoundError"],
        ),
        ("qubo", "--solver", "biqbin:BQPSolver", ["it belongs to BQPSolver, not QUBOSolver"]),
        ("maxcut", "--format", "biqbin:QuboFromJson", ["ProblemQubo"]),
        ("qubo", "--writer", "biqbin:QUBOSolver", ["ToFile"]),
        (
            "maxcut",
            "--writer",
            f"{__name__}:OwnWriter",
            ["writer OwnWriter does not fit problem 'maxcut'", "'qubo'"],
        ),
        ("qubo", "--writer", "biqbin:ToFile", ["ToFile is abstract", "write"]),
    ],
    ids=["unknown-name", "import-error", "solver-family", "reader-family", "wrong-base"]
    + ["writer-family", "abstract"],
)
def test_wrong_component_is_an_argparse_error(capsys, problem, option, value, messages):
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse(problem, ["x.json", option, value])
    assert exit_info.value.code == 2
    usage, found, message = capsys.readouterr().err.partition(f"argument {option}: ")
    assert f"mpirun [-n N] python3 {SCRIPTS[problem]}" in usage
    assert found
    for text in messages:
        assert text in message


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
def test_register_solver_rejects(qubo_solvers, problem, name, solver, message):
    with pytest.raises(ValueError, match=message):
        register_solver(problem, name, solver)
    assert qubo_solvers == {"default": QUBOSolver}


def test_register_solver_same_class_twice(qubo_solvers):
    register_solver("qubo", "other", OtherQuboSolver)
    register_solver("qubo", "other", OtherQuboSolver)
    assert qubo_solvers == {"default": QUBOSolver, "other": OtherQuboSolver}


# -------------------------------------------------------------------- custom solver options


class NoSuperSolver(QUBOSolver):
    @classmethod
    def register_arguments(cls, parser):
        parser.add_argument("--extra")


@pytest.mark.parametrize("argv", [[], ["-p", "foo"]], ids=["no-options", "missing-option-given"])
def test_solver_without_super_options_is_an_argparse_error(qubo_solvers, capsys, argv):
    qubo_solvers["no-super"] = NoSuperSolver
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", *argv], solver="no-super")
    assert exit_info.value.code == 2
    assert (
        "component NoSuperSolver did not register 'params'; call super().register_arguments(parser)"
        in capsys.readouterr().err
    )


class FormaSolver(QUBOSolver):
    """Its option is spelled like an abbreviation of ``--format``."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.add_argument("--forma")


def test_plugin_option_that_changes_a_selector_is_an_error(qubo_solvers, capsys):
    register_solver("qubo", "forma", FormaSolver)
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--solver", "forma", "--forma", "qplib"])
    assert exit_info.value.code == 2
    assert "option --format was parsed differently" in capsys.readouterr().err


class ExclusiveOptionsSolver(QUBOSolver):
    """Has two options that cannot be used together."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--restarts", type=int)
        group.add_argument("--budget", type=float)


def test_script_solver_with_mutually_exclusive_options(qubo_solvers, capsys):
    register_solver("qubo", "exclusive", ExclusiveOptionsSolver)
    _, args = pipeline_parse("qubo", ["x.json", "--restarts", "3"], solver="exclusive")
    assert args.restarts == 3

    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--restarts", "3", "--budget", "1.5"], solver="exclusive")
    assert exit_info.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


class OwnDefaultsSolver(QUBOSolver):
    """Changes the default of an option that it inherits."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.set_defaults(params="my_params")


def test_script_solver_that_changes_a_default(qubo_solvers):
    register_solver("qubo", "own-defaults", OwnDefaultsSolver)
    _, args = pipeline_parse("qubo", ["x.json"], solver="own-defaults")
    assert args.params == "my_params"


def test_subclass_changes_the_dwave_sampler(monkeypatch):
    pytest.importorskip("dwave.samplers")
    from biqbin_heuristic import QuboDwaveSampler

    class OwnSampler(QuboDwaveSampler):
        def __init__(self, problem, **kwargs):
            self.kwargs = kwargs

        @classmethod
        def from_args(cls, args, problem):
            return super().from_args(args, problem, sampler="mine", num_reads=50)

    monkeypatch.setattr("biqbin.biqbin_base.get_rank", lambda: 0)
    args = Namespace(params="params", time=0, solution=None, collect_root_data=False)
    solver = OwnSampler.from_args(args, "the-problem")
    assert solver.kwargs["sampler"] == "mine"
    assert solver.kwargs["num_reads"] == 50


# -------------------------------------------------------------------------- general command


def test_general_command_requires_problem(capsys):
    with pytest.raises(SystemExit) as exit_info:
        general_parse(["x.json"])
    assert exit_info.value.code == 2
    assert "the following arguments are required: --problem" in capsys.readouterr().err


def test_general_command_help_without_problem(capsys):
    with pytest.raises(SystemExit) as exit_info:
        general_parse(["-h"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    usage = "mpirun [-n N] python3 -m biqbin --problem PROBLEM problem_instance [options]"
    for text in ("maxcut", "qubo", "bqp", usage):
        assert text in out


def test_general_command_uses_default_reader_of_problem():
    pipeline, args = general_parse(["--problem", "bqp", "x.data"])
    assert pipeline.reader is BQPFromBQPFile
    assert args.format == "bqp"


# ------------------------------------------------------------------------------- config file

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
                "time": 5400,  # 90 minutes
                "output": "cfg.json",
                "overwrite": True,
            },
        ),
        (
            ["-v", "-t", "1:30", "-o", "cli.json", "--no-overwrite"],
            {
                "verbose": 2,  # -v adds to the config's 1
                "optimize": True,
                "time": 90,
                "output": "cli.json",
                "overwrite": False,
            },
        ),
    ],
    ids=["config", "command-line"],
)
def test_config_is_between_defaults_and_command_line(tmp_path, argv, expected):
    config = tmp_path / "run.toml"
    config.write_text(RUN_CONFIG)
    _, args = pipeline_parse("qubo", ["x.json", "--config", str(config), *argv])
    assert {dest: getattr(args, dest) for dest in expected} == expected


class FlagsSolver(QUBOSolver):
    """Has a flag that is on by default, one with its own constant and an optional value."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.set_defaults(collect_root_data=True)
        parser.add_argument(
            "--fast", action="store_const", const="fast", dest="mode", default="exact"
        )
        parser.add_argument("--polish", nargs="?", const="5:00", type=parse_time_limit)


@pytest.mark.parametrize(
    ("line", "dest", "expected"),
    [
        ("collect-root-data = false", "collect_root_data", False),
        ("fast = false", "mode", "exact"),
        ("polish = true", "polish", 300),
    ],
    ids=["on-by-default", "other-constant", "without-value"],
)
def test_config_boolean_of_a_custom_option(qubo_solvers, tmp_path, line, dest, expected):
    register_solver("qubo", "flags", FlagsSolver)
    config = tmp_path / "run.toml"
    config.write_text(f"[solver]\n{line}\n")
    _, args = pipeline_parse("qubo", ["x.json", "--config", str(config)], solver="flags")
    assert getattr(args, dest) == expected


def test_selector_on_command_line_beats_config(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('[pipeline]\nformat = "qplib"\n')
    pipeline, args = pipeline_parse("qubo", ["x.json", "--config", str(config), "--format", "mm"])
    assert pipeline.reader is QuboFromMatrixMarket
    assert args.format == "mm"


def test_problem_on_command_line_beats_config(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('[pipeline]\nproblem = "qubo"\n')
    pipeline, args = general_parse(["x.data", "--config", str(config), "--problem", "bqp"])
    assert pipeline.reader is BQPFromBQPFile
    assert args.problem == "bqp"


@pytest.mark.parametrize(
    ("name", "reader"),
    [("QPLIB", QuboFromQPLIB), (f"{__name__}:OwnReader", OwnReader)],
    ids=["registered-name", "custom-class"],
)
def test_config_selects_reader_writer_and_log_dir(tmp_path, name, reader):
    config = tmp_path / "run.toml"
    config.write_text(
        f'[pipeline]\nformat = "{name}"\nwriter = "{__name__}:OwnWriter"\nlog_dir = "logs"\n'
    )
    pipeline, args = pipeline_parse("qubo", ["x.qplib", "--config", str(config)])
    assert pipeline.reader is reader
    assert pipeline.writer is OwnWriter
    assert args.log_dir == "logs"


@pytest.mark.parametrize(
    ("content", "messages"),
    [
        ("[solvr]\ntime = 5", ["unknown table [solvr]"]),
        ("[writer]\ntime = 5", ["key 'time' belongs in [solver], not [writer]"]),
        ('[problem]\noptimize = "yes"', ["[problem] optimize must be true or false"]),
        ('[solver]\ntime = "1:2:3:4"', ["[solver] time: Invalid time format: 1:2:3:4"]),
        ('[pipeline]\nproblem = "bqp"', ["[pipeline] problem = 'bqp'", "'qubo'"]),
        (
            "[writer]\nouput = 'x'",
            ["unknown key 'ouput' in [writer]; valid: output, overwrite"],
        ),
        (
            '[pipeline]\nsolver = "tests.biqbin_custom_solvers:TestTrackerSolver"\n'
            "[solver]\ntest-case = 99",
            ["[solver] test-case: 99 is not one of (0, 1,"],
        ),
        ("[solver.parameters]\nhep_iter = 5", ["[solver.parameters]", "'hep_iter'"]),
        ("[solver.parameters]\nhept_iter = '5'", ["[solver.parameters]", "hept_iter must be"]),
        ("[solver.parameters]\nhept_iter = 5.7", ["[solver.parameters]", "hept_iter must be"]),
        (
            "[solver.parameters]\nbranchingStrategy = 2",
            ["[solver.parameters]", "branchingStrategy must be 0 or 1, got 2"],
        ),
        ("[solver.parameters]\nhept_iter = true", ["[solver.parameters]", "hept_iter must be"]),
        ('[solver]\nparams = "params"', ["unknown key 'params' in [solver]"]),
        (
            "[solver.parameters]\nroot = 2",
            [
                "[solver.parameters]",
                "root must be 1 or 0 (or true or false in TOML or Python), got 2",
            ],
        ),
        ("[solver.parameters]\nhept_iter = -1", ["[solver.parameters]", "hept_iter must be"]),
        (
            "[solver.parameters]\nhept_iter = 3000000000",
            ["[solver.parameters]", "hept_iter must be", "2147483647"],
        ),
        (
            "[solver.parameters]\ntime_limit = 60",
            ["[solver.parameters]", "time_limit", "use [solver] time"],
        ),
        (
            "[solver.parameters]\nTriIneq = 100",
            ["[solver.parameters]", "TriIneq", "set adjust_TriIneq = 0"],
        ),
    ],
    ids=["unknown-table", "wrong-section", "not-a-boolean", "bad-value", "other-problem"]
    + ["unknown-key", "not-a-choice"]
    + ["parameter-unknown", "parameter-string", "parameter-fraction"]
    + ["parameter-branchingStrategy"]
    + ["parameter-boolean-for-a-number", "params-key", "parameter-number-for-a-boolean"]
    + ["parameter-negative", "parameter-too-large", "parameter-time-limit", "parameter-TriIneq"],
)
def test_config_mistake_is_an_argparse_error(capsys, tmp_path, content, messages):
    config = tmp_path / "run.toml"
    config.write_text(content)
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--config", str(config)])
    assert exit_info.value.code == 2
    _, found, message = capsys.readouterr().err.partition(f"config file '{config}'")
    assert found
    for text in messages:
        assert text in message


def test_missing_config_file_is_an_argparse_error(capsys, tmp_path):
    config = tmp_path / "missing.toml"
    with pytest.raises(SystemExit) as exit_info:
        pipeline_parse("qubo", ["x.json", "--config", str(config)])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert f"config file '{config}'" in err
    assert "No such file" in err


def test_config_parameters_are_completed_with_the_defaults(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text("[solver.parameters]\nhept_iter = 9\nadjust_TriIneq = false\nTriIneq = 100\n")
    _, args = pipeline_parse("qubo", ["x.json", "--config", str(config)])
    expected = default_parameters()
    del expected["time_limit"]
    expected.update(hept_iter=9, adjust_TriIneq=0, TriIneq=100)
    assert args.params == expected


class ParametersOptionSolver(QUBOSolver):
    """Its own option has the name of the config table of the solver parameters."""

    @classmethod
    def register_arguments(cls, parser):
        super().register_arguments(parser)
        parser.add_argument("--parameters")


def test_config_value_of_a_custom_parameters_option(qubo_solvers, tmp_path):
    register_solver("qubo", "own-parameters", ParametersOptionSolver)
    config = tmp_path / "run.toml"
    config.write_text('[solver]\nparameters = "mine"\n')
    argv = ["x.json", "--config", str(config)]
    _, args = pipeline_parse("qubo", argv, solver="own-parameters")
    assert args.parameters == "mine"


# ----------------------------------------------------------------------- the file of a run


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Call ``main`` in a directory with run files; returns the arguments of the run."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "params").write_text("pent_iter = 6\n")
    (tmp_path / "params.toml").write_text(
        "[problem]\noptimize = true\n[solver.parameters]\npent_iter = 7\n"
    )
    (tmp_path / "named.toml").write_text("[solver.parameters]\npent_iter = 8\n")
    (tmp_path / "no-table.toml").write_text("[problem]\noptimize = true\n")
    monkeypatch.setattr(Pipeline, "run", lambda self, args: args)

    def run(argv, **kwargs):
        return main(["x.json", *argv], prog="biqbin_qubo.py", problem="qubo", **kwargs)

    return run


@pytest.mark.parametrize(
    ("argv", "kwargs", "optimize", "pent_iter"),
    [
        ([], {}, True, 7),
        (["--config", "params"], {}, False, 6),
        (["-p", "named.toml"], {}, False, 8),
        (["--params", "no-table.toml"], {}, True, 5),
        ([], {"default_config": None}, False, 6),
        ([], {"default_config": "missing.toml"}, False, 6),
    ],
    ids=["params.toml", "text-file", "toml-file", "no-table", "turned-off", "no-file"],
)
def test_run_reads_one_file(run_main, argv, kwargs, optimize, pent_iter):
    args = run_main(argv, **kwargs)
    assert args.optimize is optimize
    assert load_parameters(args.params)["pent_iter"] == pent_iter


def test_file_option_after_another_flag_is_an_argparse_error(capsys, run_main):
    with pytest.raises(SystemExit) as exit_info:
        run_main(["-wp", "named.toml"])
    assert exit_info.value.code == 2
    assert "option --config was parsed differently" in capsys.readouterr().err


def test_mistake_in_params_toml_is_an_argparse_error(capsys, tmp_path, run_main):
    (tmp_path / "params.toml").write_text("[solver.parameters]\nhep_iter = 5\n")
    with pytest.raises(SystemExit) as exit_info:
        run_main([])
    assert exit_info.value.code == 2
    assert "config file 'params.toml': [solver.parameters]" in capsys.readouterr().err


@pytest.mark.parametrize("problem", list(SCRIPTS))
def test_shipped_params_toml_changes_no_option(problem):
    _, expected = pipeline_parse(problem, ["x.json"])
    _, args = pipeline_parse(problem, ["x.json"], default_config="params.toml")
    assert args.config == "params.toml"
    parameters = load_parameters(expected.params)
    assert vars(args) == {**vars(expected), "config": "params.toml", "params": parameters}


# ----------------------------------------------------------------------------- Pipeline.run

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
def test_run_calls_stages_in_order(monkeypatch, run_calls, rank, result, expected):
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: rank)
    args = Namespace(log_dir=None, verbose=0)
    assert recording_pipeline(run_calls, result).run(args) == 0
    assert run_calls == expected


def test_run_passes_log_dir_and_rank_to_rank_logging(monkeypatch, run_calls):
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: 2)
    monkeypatch.setattr(
        "biqbin.pipeline.configure_rank_logging",
        lambda directory, rank: run_calls.append((directory, rank)),
    )
    recording_pipeline(run_calls, None).run(Namespace(log_dir="logs", verbose=0))
    assert ("logs", 2) in run_calls


def test_log_names_the_file_of_the_run(monkeypatch, run_calls, caplog):
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: 0)
    monkeypatch.setattr(biqbin_logging.logger, "propagate", True)  # caplog is on the root logger
    caplog.set_level(logging.INFO, logger="biqbin")
    args = Namespace(log_dir=None, verbose=1, config="params.toml")
    recording_pipeline(run_calls, {"maxcut": {}}).run(args)
    load_parameters("params")  # the solver's constructor reads a text file
    assert caplog.messages == [
        "using the config file 'params.toml'",
        "using the parameter file 'params'",
    ]


def test_run_without_result_on_rank0_raises(monkeypatch, run_calls):
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: 0)
    with pytest.raises(ValueError, match="not found"):
        recording_pipeline(run_calls, None).run(Namespace(log_dir=None, verbose=0))


@pytest.mark.parametrize(
    ("component", "rank", "error"),
    [("reader", 1, ValueError("boom")), ("solver", 0, SystemExit("boom"))],
)
def test_run_setup_error_reports_and_aborts(monkeypatch, run_calls, capsys, component, rank, error):
    def fail(*args):
        raise error

    events = []
    pipeline = recording_pipeline(run_calls, None)
    monkeypatch.setattr(getattr(pipeline, component), "from_args", fail)
    monkeypatch.setattr("biqbin.pipeline.get_rank", lambda: rank)
    # Read stderr when the wait starts: the message must be printed by then.
    monkeypatch.setattr(
        "biqbin.pipeline.time.sleep",
        lambda seconds: events.append(("wait", seconds, capsys.readouterr().err)),
    )
    monkeypatch.setattr("biqbin.pipeline.abort_mpi", lambda code: events.append(("abort", code)))

    with pytest.raises(type(error)) as raised:
        pipeline.run(Namespace(log_dir=None, verbose=0))

    assert raised.value is error
    assert [event[0] for event in events] == ["wait", "abort"]
    (_, seconds, stderr), (_, code) = events
    assert seconds > 0
    assert f"BiqBin rank {rank}: {type(error).__name__}: boom" in stderr
    assert "Traceback" in stderr
    assert code == 10
    assert "solve" not in run_calls
