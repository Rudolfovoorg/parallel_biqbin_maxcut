"""Runtime pipeline: build a problem CLI from its components and run them in order.

The stages are reader (``--format``) -> problem -> solver (``--solver``) -> solution -> writer
(``--writer``). Each component adds its own command-line options with ``register_arguments`` and
is built from the parsed arguments with ``from_args``. ``--config`` names a TOML file with values
for the same options.
"""

import importlib
import logging
import sys
import time
import traceback
import warnings
from argparse import SUPPRESS, ArgumentParser, Namespace, RawDescriptionHelpFormatter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from biqbin import get_rank, init
from biqbin.biqbin_base import BQPSolver, MaxCutSolver, QUBOSolver
from biqbin.biqbin_module import abort_mpi
from biqbin.config import TABLES, config_values, load_config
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
from biqbin.logging import configure_logging, configure_rank_logging
from biqbin.problem import ProblemBQP, ProblemMaxCut, ProblemQubo
from biqbin.solution import SolutionBQP, SolutionMaxCut, SolutionQubo


@dataclass(frozen=True)
class ProblemType:
    """A problem family and the components that may run for it.

    Attributes:
        name: Problem type name: ``"maxcut"``, ``"qubo"`` or ``"bqp"``.
        description: Description shown in the CLI help.
        problem: Required base class of the reader's ``problem_class``.
        solution: Required base class of the solver's ``solution_class``.
        solver_base: Solver family: ``MaxCutSolver``, ``QUBOSolver`` or ``BQPSolver``.
        readers: Reader classes by ``--format`` name.
        default_reader: ``--format`` name used when none is given.
        solvers: Solver classes by name; extend it with ``register_solver``.
        writers: Writer classes by name.
        default_solver: Solver name used when none is given.
        default_writer: Writer name used when none is given.
    """

    name: str
    description: str
    problem: type[ProblemMaxCut]
    solution: type[SolutionMaxCut]
    solver_base: type[MaxCutSolver]
    readers: dict[str, type[FromFile]]
    default_reader: str
    solvers: dict[str, type[MaxCutSolver]]
    writers: dict[str, type[ToFile]]
    default_solver: str = "default"
    default_writer: str = "json"


PROBLEM_TYPES: dict[str, ProblemType] = {
    "maxcut": ProblemType(
        name="maxcut",
        description="Biqbin Maxcut solver",
        problem=ProblemMaxCut,
        solution=SolutionMaxCut,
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
        problem=ProblemQubo,
        solution=SolutionQubo,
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
        problem=ProblemBQP,
        solution=SolutionBQP,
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

_FORMAT_HELP = {
    None: "problem instance file format; the names depend on the problem type",
    "maxcut": "Max-Cut problem instance file format. mm is MatrixMarket, ew is edge-weight Stanford GSet style",
    "qubo": "QUBO problem instance file format. Valid formats are ('json', 'mm', 'ew', 'qplib')",
    "bqp": "BQP problem instance file format. Valid formats are ('json', 'bqp', 'sparse', 'dense'); Defaults to 'bqp'",
}

# A class's family is the first of these in its MRO. issubclass does not tell families apart:
# the QUBO and BQP classes subclass the Max-Cut ones.
_SOLVER_FAMILIES = (QUBOSolver, BQPSolver, MaxCutSolver)
_PROBLEM_FAMILIES = (ProblemQubo, ProblemBQP, ProblemMaxCut)

_SECTIONS = TABLES[1:]  # without "pipeline"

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
            f"expected a {base.__name__} subclass, got family {getattr(family, '__name__', None)}"
        )
    if not issubclass(solver.solution_class, problem_type.solution):
        raise ValueError(
            f"solver {solver.__name__} does not fit problem {problem_type.name!r}: its "
            f"solution_class {solver.solution_class.__name__} is not a subclass of "
            f"{problem_type.solution.__name__}"
        )


def register_solver(problem: str, name: str, solver: type[MaxCutSolver]) -> None:
    """Make a solver class selectable by name for a problem type.

    The solver must belong to the problem's family: the first of ``QUBOSolver``, ``BQPSolver``
    and ``MaxCutSolver`` in its MRO must be the type's ``solver_base``, and its
    ``solution_class`` must subclass the type's ``solution``. Registering the same class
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
    else:
        name = value.lower() if option == "format" else value
        if name not in registry:
            names = tuple(registry)
            raise ValueError(
                f"invalid format: {name}, choose from {names}"
                if option == "format"
                else f"unknown {option} '{name}', choose from {names} or module:Class"
            )
        component = registry[name]

    if not (isinstance(component, type) and issubclass(component, base)):
        raise ValueError(f"'{value}' is not a {base.__name__} subclass")
    if option == "format":
        problem_class = component.problem_class
        if _family(problem_class, _PROBLEM_FAMILIES) is not problem_type.problem:
            raise ValueError(
                f"reader {component.__name__} does not fit problem {problem_type.name!r}: its "
                f"problem_class is {problem_class.__name__}, expected {problem_type.problem.__name__}"
            )
    elif option == "solver":
        _check_solver(problem_type, component)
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
            reader = self.reader.from_args(args)
            problem = self.reader.problem_class.from_args(args, reader)
            solver = self.solver.from_args(args, problem)
        except BaseException as error:  # a component's sys.exit would also leave peers waiting
            try:
                print(
                    f"BiqBin rank {rank}: {type(error).__name__}: {error}",
                    traceback.format_exc(),
                    sep="\n",
                    file=sys.stderr,
                    flush=True,
                )
                # MPI_Abort can end the job before mpiexec has forwarded the message.
                time.sleep(0.5)
            finally:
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


class _OptionsOnly:
    """Forwards options only; positionals, ``required=`` and mutual exclusion are dropped."""

    def __init__(self, parser: ArgumentParser) -> None:
        self._parser = parser

    def add_argument(self, *names, **kwargs):
        if not names or names[0][:1] not in self._parser.prefix_chars:
            return None
        kwargs.pop("required", None)
        return self._parser.add_argument(*names, **kwargs)

    def add_mutually_exclusive_group(self, **kwargs):
        return self


def _add_pipeline_options(parser, problem: str | None, *, general: bool) -> None:
    """Add the options that no component owns.

    ``problem`` is ``None`` while the type is unknown; ``general`` adds ``--problem``.
    """
    if general:
        parser.add_argument(
            "--problem",
            choices=tuple(PROBLEM_TYPES),
            metavar="PROBLEM",
            help=f"problem type: {', '.join(PROBLEM_TYPES)}; with -h, also lists the options of its components",
        )
    parser.add_argument(
        "--format", help=f"{_FORMAT_HELP[problem]}; or module:Class for a custom reader"
    )
    parser.add_argument("--solver", help="solver: a registered name or module:Class")
    parser.add_argument("--writer", help="output writer: a registered name or module:Class")
    parser.add_argument(
        "--config", metavar="FILE", help="TOML file with option values; the command line wins"
    )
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
    if problem == "bqp" and not general:
        parser.add_argument("-j", "--json", action="store_true", help=SUPPRESS)


def _add_no_options(parser: ArgumentParser, group) -> None:
    """Add ``--no-<name>`` for each visible flag of an argument group of ``parser``."""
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


def _components(reader: type[FromFile], solver: type[MaxCutSolver], writer: type[ToFile]):
    """The five stage classes in ``_SECTIONS`` order."""
    return (reader, reader.problem_class, solver, solver.solution_class, writer)


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    prog: str,
    problem: str | None = None,
    solver: str = "default",
    description: str | None = None,
    command: str | None = None,
) -> tuple[Pipeline, Namespace]:
    """Build the CLI of a problem type from its components and parse ``argv``.

    A first pass selects the components from ``--format``, ``--solver`` and ``--writer``; the
    second pass parses every option of the selected components. Then it configures the
    ``biqbin`` logger from ``-v``. It makes no MPI call. It reads the file given to
    ``--config`` and opens no other file, but a ``module:Class`` value imports that module.

    A value on the command line wins over the config file, which wins over the option's
    default. Every flag also gets a ``--no-<name>`` option that turns it off.

    Args:
        argv: Arguments to parse; ``None`` means ``sys.argv[1:]``.
        prog: Script name shown in the usage line and in error messages.
        problem: Problem type name, a key of ``PROBLEM_TYPES``. ``None`` adds a
            ``--problem`` option that selects it; it is required unless the config file has
            ``problem``.
        solver: Name of the solver used when neither the command line nor the config file
            selects one. It must be registered for the problem type; keep the default when
            ``problem`` is ``None``.
        description: Help description; defaults to the problem type's description.
        command: Replaces ``prog`` in the usage line only, for example ``"-m biqbin"``.

    Returns:
        The selected pipeline and the parsed arguments. ``args.format`` is the reader name, or
        the ``module:Class`` text of the selected reader.

    Raises:
        ValueError: If ``problem`` or ``solver`` is not registered.
        SystemExit: On an invalid command line or config file (exit code 2), or after ``-h``.
    """
    general = problem is None
    # Every type registers the same base options, so maxcut stands in for an unknown type.
    problem_type = _problem_type("maxcut" if general else problem)
    if solver not in problem_type.solvers:
        raise ValueError(
            f"unknown solver {solver!r} for problem {problem_type.name!r}, "
            f"choose from {tuple(problem_type.solvers)}"
        )
    problem_option = "--problem PROBLEM " if general else ""
    usage = f"mpirun [-n N] python3 {command or prog} {problem_option}problem_instance [options]"

    # Phase 1 has the options of the default components, so abbreviations, short-flag clusters
    # and value errors parse as in phase 2. Deprecated options warn in phase 2 only.
    selector = ArgumentParser(prog=prog, usage=usage, add_help=False)
    # Phase 2 prints the help, unless the problem type is missing. As a plain flag it also lets
    # a cluster such as -vh parse here.
    selector.add_argument("-h", "--help", action="store_true", help=SUPPRESS)
    _add_pipeline_options(selector, problem, general=general)
    for component in _components(
        problem_type.readers[problem_type.default_reader],
        problem_type.solvers[solver],
        problem_type.writers[problem_type.default_writer],
    ):
        component.register_arguments(_OptionsOnly(selector))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selected, _ = selector.parse_known_args(argv)

    def config_error(message):
        selector.error(f"config file '{selected.config}': {message}")

    config = {}
    if selected.config is not None:
        try:
            config = load_config(selected.config)
        except ValueError as error:
            config_error(error)
    pipeline_table = config.get("pipeline", {})
    config_selectors = {}
    for key in ("problem", "format", "solver", "writer"):
        if key in pipeline_table:
            value = pipeline_table.pop(key)
            if not isinstance(value, str):
                config_error(f"[pipeline] {key} must be a string, got {value!r}")
            config_selectors[key] = value

    config_problem = config_selectors.pop("problem", None)
    if general:
        if selected.problem is None:
            selected.problem = config_problem
        if selected.problem is None:
            if not selected.help:
                selector.error("the following arguments are required: --problem")
            help_parser = ArgumentParser(
                prog=prog, usage=usage, description=description or "Biqbin solver pipeline"
            )
            _add_pipeline_options(help_parser, None, general=True)
            help_parser.print_help()
            help_parser.exit()
        try:
            problem_type = _problem_type(selected.problem)
        except ValueError as error:  # argparse has already checked a --problem value
            config_error(f"[pipeline] problem: {error}")
    elif config_problem not in (None, problem):
        config_error(f"[pipeline] problem = {config_problem!r}, but {prog} solves {problem!r}")

    defaults = {
        "format": problem_type.default_reader,
        "solver": solver,
        "writer": problem_type.default_writer,
        **config_selectors,
    }
    classes = {}
    for option, default in defaults.items():
        from_config = getattr(selected, option) is None and option in config_selectors
        if getattr(selected, option) is None:
            setattr(selected, option, default)
        try:
            classes[option] = _resolve(problem_type, option, getattr(selected, option))
        except ValueError as error:
            if from_config:
                config_error(f"[pipeline] {option}: {error}")
            selector.error(f"argument --{option}: {error}")
    reader_cls, solver_cls, writer_cls = classes.values()
    # Only the bqp script has -j; elsewhere "json" may be a component's own option.
    json_flag = problem == "bqp" and selected.json
    if json_flag:
        reader_cls = problem_type.readers["json"]

    parser = ArgumentParser(
        prog=prog,
        usage=usage,
        description=description or problem_type.description,
        epilog=_EPILOG,
        formatter_class=RawDescriptionHelpFormatter,
    )
    groups = {"pipeline": parser.add_argument_group("pipeline")}
    _add_pipeline_options(groups["pipeline"], problem_type.name, general=general)
    parser.set_defaults(**defaults)
    if general:
        parser.set_defaults(problem=config_problem)
    for section, component in zip(_SECTIONS, _components(reader_cls, solver_cls, writer_cls)):
        groups[section] = parser.add_argument_group(f"{section} ({component.__name__})")
        component.register_arguments(groups[section])
    try:
        values = config_values(
            config, {section: group._group_actions for section, group in groups.items()}
        )
    except ValueError as error:
        config_error(error)
    # Added after the config is read, so that no-<name> is not a config key.
    for group in groups.values():
        _add_no_options(parser, group)
    # argparse keeps a value that is already in the namespace instead of the option's default.
    args = parser.parse_args(argv, namespace=Namespace(**values))
    # A selected component's own option can take a value that phase 1 gave to one of these.
    for dest in ("problem", "format", "json", "solver", "writer", "config"):
        if (
            hasattr(selected, dest)
            and hasattr(args, dest)
            and getattr(selected, dest) != getattr(args, dest)
        ):
            parser.error(
                f"option --{dest} was parsed differently once all options were known; "
                "spell it out in full"
            )
    if json_flag:
        warnings.warn(
            "[DEPRECATED] `-j`, `--json` is deprecated, please use --format json", UserWarning
        )
        args.format = "json"
    elif ":" not in args.format:
        args.format = args.format.lower()

    owners = {
        "problem_instance": reader_cls,
        "optimize": reader_cls.problem_class,
        "params": solver_cls,
        "time": solver_cls,
        "solution": solver_cls,
        "collect_root_data": solver_cls,
        "output": writer_cls,
        "overwrite": writer_cls,
    }
    for dest, owner in owners.items():
        if not hasattr(args, dest):
            parser.error(
                f"component {owner.__name__} did not register {dest!r}; "
                "call super().register_arguments(parser)"
            )

    if args.log_dir == "":
        args.log_dir = Path(args.problem_instance).stem + ".logs"
    args.verbose = max(args.verbose, getattr(args, "verbose_floor", 0))
    configure_logging(
        logging.DEBUG
        if args.verbose > 1
        else logging.INFO
        if args.verbose == 1
        else logging.WARNING
    )
    return Pipeline(problem_type, reader_cls, solver_cls, writer_cls), args


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str,
    problem: str | None = None,
    solver: str = "default",
    description: str | None = None,
    command: str | None = None,
) -> int:
    """Parse the command line and run the pipeline.

    Args:
        argv: Arguments to parse; ``None`` means ``sys.argv[1:]``.
        prog: Script name shown in the usage line and in error messages.
        problem: Problem type name, a key of ``PROBLEM_TYPES``. ``None`` adds a
            ``--problem`` option that selects it; it is required unless the config file has
            ``problem``.
        solver: Name of the solver used when neither the command line nor the config file
            selects one. It must be registered for the problem type; keep the default when
            ``problem`` is ``None``.
        description: Help description; defaults to the problem type's description.
        command: Replaces ``prog`` in the usage line only, for example ``"-m biqbin"``.

    Returns:
        The exit code of ``Pipeline.run``.
    """
    pipeline, args = parse_args(
        argv,
        prog=prog,
        problem=problem,
        solver=solver,
        description=description,
        command=command,
    )
    return pipeline.run(args)
