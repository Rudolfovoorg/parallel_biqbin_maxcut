"""Runtime pipeline: build a problem CLI from its components and run them in order.

The stages are reader (``--format``) -> problem -> solver (``--solver``) -> solution -> writer
(``--writer``). Each component adds its own command-line options with ``register_arguments`` and
is built from the parsed arguments with ``from_args``. The file of a run, ``params.toml`` or the one
that ``--config`` names, gives values for the same options.
"""

import importlib
import inspect
import logging
import sys
import time
import traceback
import warnings
from argparse import SUPPRESS, ArgumentParser, Namespace, RawDescriptionHelpFormatter
from collections.abc import Sequence, Set
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from biqbin import get_rank, init
from biqbin.biqbin_base import BQPSolver, MaxCutSolver, QUBOSolver
from biqbin.biqbin_module import abort_mpi
from biqbin.config import config_values, load_config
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
from biqbin.logging import configure_logging, configure_rank_logging, logger
from biqbin.problem import ProblemBQP, ProblemMaxCut, ProblemQubo


@dataclass(frozen=True)
class ProblemType:
    """A problem family and the components that may run for it.

    Attributes:
        name: Problem type name: ``"maxcut"``, ``"qubo"`` or ``"bqp"``.
        description: Description shown in the CLI help.
        problem_base: Required base class of the reader's ``problem_class``.
        solver_base: Solver family: ``MaxCutSolver``, ``QUBOSolver`` or ``BQPSolver``.
        readers: Reader classes by ``--format`` name.
        default_reader: ``--format`` name used when none is given.
        solvers: Solver classes by name; extend it with ``register_solver``.
        writers: Writer classes by name.
        default_writer: Writer name used when none is given.
    """

    name: str
    description: str
    problem_base: type[ProblemMaxCut]
    solver_base: type[MaxCutSolver]
    readers: dict[str, type[FromFile]]
    default_reader: str
    solvers: dict[str, type[MaxCutSolver]]
    writers: dict[str, type[ToFile]]
    default_writer: str = "json"


PROBLEM_TYPES: dict[str, ProblemType] = {
    "maxcut": ProblemType(
        name="maxcut",
        description="Biqbin Maxcut solver",
        problem_base=ProblemMaxCut,
        solver_base=MaxCutSolver,
        readers={
            "json": MaxCutFromJson,
            "mm": MaxCutFromMatrixMarket,
            "ew": MaxCutFromEdgeWeights,
        },
        default_reader="json",
        solvers={"default": MaxCutSolver},
        writers={"json": MaxCutSolutionToJson},
    ),
    "qubo": ProblemType(
        name="qubo",
        description="Biqbin QUBO solver",
        problem_base=ProblemQubo,
        solver_base=QUBOSolver,
        readers={
            "json": QuboFromJson,
            "mm": QuboFromMatrixMarket,
            "ew": QuboFromEdgeWeights,
            "qplib": QuboFromQPLIB,
        },
        default_reader="json",
        solvers={"default": QUBOSolver},
        writers={"json": QuboSolutionToJson},
    ),
    "bqp": ProblemType(
        name="bqp",
        description="Biqbin BQP solver",
        problem_base=ProblemBQP,
        solver_base=BQPSolver,
        readers={
            "json": BQPFromJson,
            "bqp": BQPFromBQPFile,
            "sparse": BQPFromQBOSparse,
            "dense": BQPFromQBODense,
        },
        default_reader="bqp",
        solvers={"default": BQPSolver},
        writers={"json": BQPToJson},
    ),
}
"""Problem types by name."""

# A class's family is the first of these in its MRO. issubclass does not tell families apart:
# the QUBO and BQP classes subclass the Max-Cut ones.
_SOLVER_FAMILIES = (QUBOSolver, BQPSolver, MaxCutSolver)
_PROBLEM_FAMILIES = (ProblemQubo, ProblemBQP, ProblemMaxCut)

_EPILOG = (
    "reader (--format) -> problem -> solver (--solver) -> solution -> writer (--writer)\n"
    "For more information please visit https://github.com/Rudolfovoorg/parallel_biqbin_maxcut"
)


def _problem_type(problem: str) -> ProblemType:
    try:
        return PROBLEM_TYPES[problem]
    except KeyError:
        raise ValueError(
            f"unknown problem type {problem!r}, choose from {tuple(PROBLEM_TYPES)}"
        ) from None


def _family(cls: type, families: tuple[type, ...]) -> type | None:
    return next((base for base in cls.__mro__ if base in families), None)


def _check_solver(problem_type: ProblemType, solver: type[MaxCutSolver]) -> None:
    """Raise ``ValueError`` if the solver does not belong to the problem's family."""
    base = problem_type.solver_base
    family = _family(solver, _SOLVER_FAMILIES)
    if family is not base:
        raise ValueError(
            f"solver {solver.__name__} does not fit problem {problem_type.name!r}: "
            f"it belongs to {getattr(family, '__name__', None)}, not {base.__name__}"
        )
    if not issubclass(solver.solution_class, base.solution_class):
        raise ValueError(
            f"solver {solver.__name__} does not fit problem {problem_type.name!r}: its "
            f"solution_class {solver.solution_class.__name__} is not a subclass of "
            f"{base.solution_class.__name__}"
        )


def register_solver(problem: str, name: str, solver: type[MaxCutSolver]) -> None:
    """Make a solver class selectable by name for a problem type.

    The solver must belong to the problem's family: the first of ``QUBOSolver``, ``BQPSolver``
    and ``MaxCutSolver`` in its MRO must be the type's ``solver_base``, and its
    ``solution_class`` must subclass the one of ``solver_base``. Registering the same class
    under the same name again does nothing.

    Args:
        problem: Problem type name, a key of ``PROBLEM_TYPES``.
        name: Name to register the solver under.
        solver: Solver class.

    Raises:
        ValueError: If the problem type is unknown, the name is bound to another class, or
            the solver does not belong to the problem's family.
    """
    problem_type = _problem_type(problem)
    bound = problem_type.solvers.get(name)
    if bound is not None and bound is not solver:
        raise ValueError(
            f"solver name {name!r} of problem {problem!r} is already bound to {bound.__name__}"
        )
    _check_solver(problem_type, solver)
    problem_type.solvers[name] = solver


def _resolve(problem_type: ProblemType, option: str, value: str) -> type:
    """The class that ``--<option> <value>`` names; ``ValueError`` if it does not fit."""
    registry, base = {
        "format": (problem_type.readers, FromFile),
        "solver": (problem_type.solvers, MaxCutSolver),
        "writer": (problem_type.writers, ToFile),
    }[option]
    if ":" in value:
        module_name, _, class_name = value.partition(":")
        try:
            component = getattr(importlib.import_module(module_name), class_name)
        except Exception as error:  # importing runs the user's module, which may raise anything
            raise ValueError(f"cannot import '{value}': {type(error).__name__}: {error}") from error
    elif value in registry:
        component = registry[value]
    else:
        raise ValueError(
            f"invalid {option}: {value}, choose from {tuple(registry)} or module:Class"
        )

    if not (isinstance(component, type) and issubclass(component, base)):
        raise ValueError(f"'{value}' is not a {base.__name__} subclass")
    if inspect.isabstract(component):
        missing = ", ".join(sorted(component.__abstractmethods__))
        raise ValueError(f"{component.__name__} is abstract, it does not implement: {missing}")
    if option == "format":
        problem_class = component.problem_class
        problem_base = problem_type.problem_base
        if _family(problem_class, _PROBLEM_FAMILIES) is not problem_base:
            raise ValueError(
                f"reader {component.__name__} does not fit problem {problem_type.name!r}: its "
                f"problem_class is {problem_class.__name__}, expected {problem_base.__name__}"
            )
    elif option == "solver":
        _check_solver(problem_type, component)
    else:
        # A writer that subclasses no registered writer cannot be checked.
        fits = [
            other.name
            for other in PROBLEM_TYPES.values()
            if issubclass(component, tuple(other.writers.values()))
        ]
        if fits and problem_type.name not in fits:
            raise ValueError(
                f"writer {component.__name__} does not fit problem {problem_type.name!r}: "
                f"it belongs to problem {fits[0]!r}"
            )
    return component


@dataclass(frozen=True)
class Pipeline:
    """The components selected for one run.

    The problem class is ``reader.problem_class`` and the solution class is
    ``solver.solution_class``.

    Attributes:
        problem_type: Problem type of the run.
        reader: Reader class.
        solver: Solver class.
        writer: Writer class.
    """

    problem_type: ProblemType
    reader: type[FromFile]
    solver: type[MaxCutSolver]
    writer: type[ToFile]

    def run(self, args: Namespace) -> int:
        """Initialize MPI and run every stage; only rank 0 prints and writes the solution.

        An error on any rank before the solve (rank logging, reader, problem or solver) is
        printed to stderr and aborts the MPI job with code 10, so peers cannot hang.

        Args:
            args: Arguments returned by ``parse_args``.

        Returns:
            The exit code, 0.

        Raises:
            ValueError: On rank 0, if the solver returns no result.
        """
        init()
        rank = get_rank()
        try:
            configure_rank_logging(args.log_dir, rank)
            if rank == 0 and getattr(args, "config", None):
                logger.info(f"using the config file '{args.config}'")
            reader = self.reader.from_args(args)
            problem = self.reader.problem_class.from_args(args, reader)
            solver = self.solver.from_args(args, problem)
        except BaseException as error:  # a component's sys.exit would also leave peers waiting
            try:
                message = f"BiqBin rank {rank}: {type(error).__name__}: {error}"
                print(message, traceback.format_exc(), sep="\n", file=sys.stderr, flush=True)
                # MPI_Abort can end the job before mpiexec has forwarded the message.
                time.sleep(0.5)
            finally:  # abort even if printing fails
                abort_mpi(10)
            raise
        result = solver.solve()
        if rank == 0:
            if result is None:
                raise ValueError(f"Solution to problem {problem} not found!")
            solution = self.solver.solution_class.from_args(args, result, problem)
            solution.print_computed_solution(args.verbose)
            self.writer.from_args(args, solution).write_from_args(args)
        return 0


def _format_name(value: str) -> str:
    """Reader names are lower case; a ``module:Class`` value is kept as it is."""
    return value if ":" in value else value.lower()


def _format_help(problem_type: ProblemType | None) -> str:
    if problem_type is None:
        names = "the names depend on the problem type"
    else:
        notes = {
            "mm": "MatrixMarket",
            "ew": "edge weights, GSet style",
            problem_type.default_reader: "default",
        }
        names = ", ".join(
            f"{name} ({notes[name]})" if name in notes else name for name in problem_type.readers
        )
    return f"problem instance file format: {names}; or module:Class for a custom reader"


def _add_selectors(parser, problem_type: ProblemType | None, *, general: bool) -> None:
    """Add the options that select the components.

    ``problem_type`` is ``None`` while it is unknown. ``general`` means ``python -m biqbin``,
    which also has ``--problem``.
    """
    if general:
        parser.add_argument(
            "--problem",
            choices=tuple(PROBLEM_TYPES),
            metavar="PROBLEM",
            help=f"problem type: {', '.join(PROBLEM_TYPES)}; with -h, also lists the options of its components",
        )
    parser.add_argument("--format", type=_format_name, help=_format_help(problem_type))
    parser.add_argument("--solver", help="solver: a registered name or module:Class")
    parser.add_argument("--writer", help="output writer: a registered name or module:Class")
    parser.add_argument(
        "--config",
        "-p",
        "--params",
        metavar="FILE",
        help="the file of the run: option values if it ends in .toml, else only solver parameters; "
        "the command line wins; -p and --params are older names (default: the program's own file, "
        'normally "params.toml", if it exists, else "params")',
    )


def _add_pipeline_options(parser, problem_type: ProblemType | None, *, general: bool) -> None:
    """Add all options that no component owns; the arguments are those of ``_add_selectors``."""
    _add_selectors(parser, problem_type, general=general)
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increases logging level from WARNING to -v for INFO or -vv for DEBUG",
    )
    parser.add_argument(
        "--log-dir",
        nargs="?",
        const="",
        metavar="LOG_DIR",
        help="also log to one file per MPI rank; optional directory defaults to <input stem>.logs in the current directory",
    )
    if not general and problem_type.name == "bqp":
        parser.add_argument("-j", "--json", action="store_true", help=SUPPRESS)


def _add_no_options(parser: ArgumentParser, group) -> None:
    """Add ``--no-<name>`` for each visible ``store_true`` option of an argument group."""
    for action in tuple(group._group_actions):
        name = next((s[2:] for s in action.option_strings if s.startswith("--")), None)
        if (
            name is not None
            and action.nargs == 0
            and action.const is True
            and action.help != SUPPRESS
            and f"--no-{name}" not in parser._option_string_actions
        ):
            group.add_argument(
                f"--no-{name}",
                action="store_false",
                dest=action.dest,
                default=SUPPRESS,
                help=f"turn off --{name}",
            )


def _config_error(parser: ArgumentParser, path: str, message: object) -> NoReturn:
    parser.error(f"config file '{path}': {message}")


def _exit_without_problem(
    prog: str, usage: str, description: str | None, argv: Sequence[str] | None
) -> NoReturn:
    """Print the help if ``argv`` asks for it, else report the missing ``--problem``."""
    parser = ArgumentParser(
        prog=prog, usage=usage, description=description or "Biqbin solver pipeline"
    )
    _add_pipeline_options(parser, None, general=True)
    parser.parse_known_args(argv)  # exits if -h is given
    parser.error("the following arguments are required: --problem")


def _select_components(
    parser: ArgumentParser,
    problem_type: ProblemType,
    selected: dict[str, str | None],
    from_file: Set[str],
) -> dict[str, type]:
    """The class of each stage; ``from_file`` names the options that the config file selected."""
    classes = {}
    for option in ("format", "solver", "writer"):
        try:
            classes[option] = _resolve(problem_type, option, selected[option])
        except ValueError as error:
            if option in from_file:
                _config_error(parser, selected["config"], f"[pipeline] {option}: {error}")
            parser.error(f"argument --{option}: {error}")
    return {
        "reader": classes["format"],
        "problem": classes["format"].problem_class,
        "solver": classes["solver"],
        "solution": classes["solver"].solution_class,
        "writer": classes["writer"],
    }


# The options that every run needs, by the stage that registers them.
_BASE_OPTIONS = {
    "reader": ("problem_instance",),
    "problem": ("optimize",),
    "solver": ("params", "time", "solution", "collect_root_data"),
    "writer": ("output", "overwrite"),
}


def _check_base_options(parser: ArgumentParser, stage: str, component: type) -> None:
    """Report a base option of the stage that the component did not register."""
    # A component may set a value without an option: parser.set_defaults(params="p").
    registered = {action.dest for action in parser._actions} | parser._defaults.keys()
    for dest in _BASE_OPTIONS.get(stage, ()):
        if dest not in registered:
            parser.error(
                f"component {component.__name__} did not register {dest!r}; "
                "call super().register_arguments(parser)"
            )


def _check_selectors(
    parser: ArgumentParser, args: Namespace, selected: dict[str, str | None]
) -> None:
    """Report a selector that the two passes read differently."""
    # The first pass may read --forma as --format, and a component can own an option of that name.
    # It also skips -wp FILE, because it does not know -w.
    for dest, value in selected.items():
        if getattr(args, dest) != value:
            parser.error(
                f"option --{dest} was parsed differently once all options were known; "
                "give it on its own and spell it out in full"
            )


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    prog: str,
    problem: str | None = None,
    solver: str = "default",
    description: str | None = None,
    default_config: str | None = None,
) -> tuple[Pipeline, Namespace]:
    """Build the CLI of a problem type from its components and parse ``argv``.

    Takes the same arguments as ``main``, but reads ``params.toml`` only if ``default_config``
    names it. Parses ``argv`` twice: the first pass reads only the options that select components
    (``--problem``, ``--format``, ``--solver``, ``--writer``, ``--config``); the second reads
    every option of the selected components. Also sets the ``biqbin`` log level from ``-v``. Makes
    no MPI call and opens no file except a TOML file; a ``module:Class`` value imports that
    module.

    A value on the command line wins over the TOML file, which wins over the option's
    default. Every on/off flag (``store_true``) that ``--help`` shows also gets a ``--no-<name>``
    option that turns it off.

    Returns:
        The selected pipeline and the parsed arguments. ``args.format`` is the reader name, or
        the ``module:Class`` text of the selected reader. ``args.config`` is the path of the TOML
        file, and ``args.params`` a dict of all its solver parameters. Without a TOML file
        ``args.config`` is ``None`` and ``args.params`` the path of a text file, which the solver
        reads.

    Raises:
        ValueError: If ``problem`` is not a problem type.
        SystemExit: On an invalid command line or TOML file, or if ``solver`` is not registered
            for the problem type (exit code 2); also after ``-h``.
    """
    general = problem is None
    problem_type = None if general else _problem_type(problem)
    command = "-m biqbin --problem PROBLEM" if general else prog
    usage = f"mpirun [-n N] python3 {command} problem_instance [options]"

    # The first pass knows only the options that select the components and skips the rest.
    first_pass = ArgumentParser(prog=prog, usage=usage, add_help=False)
    _add_selectors(first_pass, problem_type, general=general)
    namespace, _ = first_pass.parse_known_args(argv)
    from_command_line = {dest: v for dest, v in vars(namespace).items() if v is not None}
    config_path = namespace.config
    if config_path is None and default_config is not None and Path(default_config).exists():
        config_path = default_config
    # The solver reads a text file itself, from the path in args.params.
    from_config, config, parameters = {}, {}, config_path
    is_toml = config_path is not None and config_path.endswith(".toml")
    if is_toml:
        try:
            from_config, config, parameters = load_config(config_path)
        except ValueError as error:
            _config_error(first_pass, config_path, error)
    if general:
        name = from_command_line.get("problem", from_config.get("problem"))
        if name is None:
            _exit_without_problem(prog, usage, description, argv)
        try:
            problem_type = _problem_type(name)
        except ValueError as error:  # argparse has already checked a --problem value
            _config_error(first_pass, config_path, f"[pipeline] problem: {error}")
    elif (other := from_config.pop("problem", problem)) != problem:
        message = f"[pipeline] problem = {other!r}, but {prog} solves {problem!r}"
        _config_error(first_pass, config_path, message)
    defaults = {
        "config": config_path,
        "format": problem_type.default_reader,
        "solver": solver,
        "writer": problem_type.default_writer,
        **from_config,
    }
    defaults["format"] = _format_name(defaults["format"])
    selected = {**defaults, **from_command_line}
    from_file = from_config.keys() - from_command_line.keys()
    stages = _select_components(first_pass, problem_type, selected, from_file)

    parser = ArgumentParser(
        prog=prog,
        usage=usage,
        description=description or problem_type.description,
        epilog=_EPILOG,
        formatter_class=RawDescriptionHelpFormatter,
    )
    groups = {"pipeline": parser.add_argument_group("pipeline")}
    _add_pipeline_options(groups["pipeline"], problem_type, general=general)
    parser.set_defaults(**defaults)
    for stage, component in stages.items():
        groups[stage] = parser.add_argument_group(f"{stage} ({component.__name__})")
        component.register_arguments(groups[stage])
        _check_base_options(parser, stage, component)
    try:
        values = config_values(config, {name: g._group_actions for name, g in groups.items()})
    except ValueError as error:
        _config_error(parser, config_path, error)
    # Added after the config is read, so that no-<name> is not a config key.
    for group in groups.values():
        _add_no_options(parser, group)
    # argparse keeps a value that is already in the namespace instead of the option's default.
    args = parser.parse_args(argv, namespace=Namespace(**values))
    _check_selectors(parser, args, selected)
    if config_path is not None:
        args.params = parameters
    if not is_toml:
        args.config = None

    reader = stages["reader"]
    # Only the bqp script has -j; elsewhere "json" may be a component's own option.
    if problem == "bqp" and args.json:
        warnings.warn(
            "[DEPRECATED] `-j`, `--json` is deprecated, please use --format json", UserWarning
        )
        args.format = "json"
        reader = problem_type.readers["json"]
    if args.log_dir == "":
        args.log_dir = Path(args.problem_instance).stem + ".logs"
    # The deprecated -d and -i of biqbin_heuristic.py set verbose_floor.
    args.verbose = max(args.verbose, getattr(args, "verbose_floor", 0))
    configure_logging([logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)])
    return Pipeline(problem_type, reader, stages["solver"], stages["writer"]), args


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str,
    problem: str | None = None,
    solver: str = "default",
    description: str | None = None,
    default_config: str | None = "params.toml",
) -> int:
    """Parse the command line and run the pipeline.

    Args:
        argv: Arguments to parse; ``None`` means ``sys.argv[1:]``.
        prog: Script name shown in error messages and in the usage line. Without ``problem``
            the usage line shows ``-m biqbin`` instead.
        problem: Problem type name, a key of ``PROBLEM_TYPES``. ``None`` adds a
            ``--problem`` option that selects it; it is required unless the TOML file has
            ``problem``.
        solver: Name of the solver used when neither the command line nor the TOML file
            selects one. It must be registered for the problem type.
        description: Help description; defaults to the problem type's description.
        default_config: File that is read without ``--config``, if it exists. The path is
            relative to the current directory. ``None`` turns this off. Without a file, the
            solver reads the text file ``params`` if it exists.

    Returns:
        The exit code of ``Pipeline.run``.
    """
    pipeline, args = parse_args(
        argv,
        prog=prog,
        problem=problem,
        solver=solver,
        description=description,
        default_config=default_config,
    )
    return pipeline.run(args)
