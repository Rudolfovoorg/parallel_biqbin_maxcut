"""Runtime pipeline: build a problem CLI from its components and run them in order.

The stages are reader (``--format``) -> problem -> solver -> solution -> writer. Each
component adds its own command-line options with ``register_arguments`` and is built from the
parsed arguments with ``from_args``.
"""

import logging
import sys
import traceback
import warnings
from argparse import (
    SUPPRESS,
    ArgumentParser,
    ArgumentTypeError,
    Namespace,
    RawDescriptionHelpFormatter,
)
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from biqbin import get_rank, init
from biqbin.biqbin_base import BQPSolver, MaxCutSolver, QUBOSolver
from biqbin.biqbin_module import abort_mpi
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
    "maxcut": "Max-Cut problem instance file format. mm is MatrixMarket, ew is edge-weight Stanford GSet style",
    "qubo": "QUBO problem instance file format. Valid formats are ('json', 'mm', 'ew', 'qplib')",
    "bqp": "BQP problem instance file format. Valid formats are ('json', 'bqp', 'sparse', 'dense'); Defaults to 'bqp'",
}

# A solver's family is the first of these in its MRO.
_SOLVER_FAMILIES = (QUBOSolver, BQPSolver, MaxCutSolver)

_SECTIONS = ("reader", "problem", "solver", "solution", "writer")

_EPILOG = (
    "reader (--format) -> problem -> solver -> solution -> writer\n"
    "For more information please visit https://github.com/Rudolfovoorg/parallel_biqbin_maxcut"
)


def _problem_type(problem: str) -> ProblemType:
    try:
        return PROBLEM_TYPES[problem]
    except KeyError:
        raise ValueError(
            f"unknown problem type {problem!r}, choose from {tuple(PROBLEM_TYPES)}"
        ) from None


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
    base = problem_type.solver_base
    family = next((cls for cls in solver.__mro__ if cls in _SOLVER_FAMILIES), None)
    if family is not base:
        raise ValueError(
            f"solver {solver.__name__} does not fit problem {problem!r}: "
            f"expected a {base.__name__} subclass, got family {getattr(family, '__name__', None)}"
        )
    if not issubclass(solver.solution_class, problem_type.solution):
        raise ValueError(
            f"solver {solver.__name__} does not fit problem {problem!r}: its solution_class "
            f"{solver.solution_class.__name__} is not a subclass of "
            f"{problem_type.solution.__name__}"
        )
    problem_type.solvers[name] = solver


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
    """Forwards ``add_argument`` for options only; positionals and ``required=`` are dropped."""

    def __init__(self, parser: ArgumentParser) -> None:
        self._parser = parser

    def add_argument(self, *names, **kwargs):
        if not names or names[0][:1] not in self._parser.prefix_chars:
            return None
        kwargs.pop("required", None)
        return self._parser.add_argument(*names, **kwargs)


def _format_type(names: Sequence[str]) -> Callable[[str], str]:
    def parse_format(value: str) -> str:
        value = value.lower()
        if value not in names:
            raise ArgumentTypeError(f"invalid format: {value}, choose from {tuple(names)}")
        return value

    return parse_format


def _add_pipeline_options(parser, problem_type: ProblemType) -> None:
    parser.add_argument(
        "--format",
        default=problem_type.default_reader,
        type=_format_type(list(problem_type.readers)),
        help=_FORMAT_HELP[problem_type.name],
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
    if problem_type.name == "bqp":
        parser.add_argument("-j", "--json", action="store_true", help=SUPPRESS)


def _components(reader: type[FromFile], solver: type[MaxCutSolver], writer: type[ToFile]):
    """The five stage classes in ``_SECTIONS`` order."""
    return (reader, reader.problem_class, solver, solver.solution_class, writer)


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    prog: str,
    problem: str,
    solver: str = "default",
    description: str | None = None,
) -> tuple[Pipeline, Namespace]:
    """Build the CLI of a problem type from its components and parse ``argv``.

    A first pass selects the reader from ``--format``; the second pass parses every option of
    the selected components. Then it configures the ``biqbin`` logger from ``-v``. It makes no
    MPI call and opens no file.

    Args:
        argv: Arguments to parse; ``None`` means ``sys.argv[1:]``.
        prog: Script name shown in the usage line and in error messages.
        problem: Problem type name, a key of ``PROBLEM_TYPES``.
        solver: Name of a solver registered for the problem type.
        description: Help description; defaults to the problem type's description.

    Returns:
        The selected pipeline and the parsed arguments. ``args.format`` is the reader name.

    Raises:
        ValueError: If ``problem`` or ``solver`` is not registered.
        SystemExit: On an invalid command line (exit code 2), or after ``-h``.
    """
    problem_type = _problem_type(problem)
    if solver not in problem_type.solvers:
        raise ValueError(
            f"unknown solver {solver!r} for problem {problem!r}, "
            f"choose from {tuple(problem_type.solvers)}"
        )
    solver_cls = problem_type.solvers[solver]
    writer_cls = problem_type.writers[problem_type.default_writer]
    usage = f"mpirun [-n N] python3 {prog} problem_instance [options]"

    # Phase 1 has the options of phase 2, so abbreviations, short-flag clusters and value
    # errors parse the same. Deprecated options warn in phase 2 only.
    selector = ArgumentParser(prog=prog, usage=usage, add_help=False)
    # Never read: phase 2 prints the help. It lets a cluster such as -vh parse here.
    selector.add_argument("-h", "--help", action="store_true", help=SUPPRESS)
    _add_pipeline_options(selector, problem_type)
    default_reader = problem_type.readers[problem_type.default_reader]
    for component in _components(default_reader, solver_cls, writer_cls):
        component.register_arguments(_OptionsOnly(selector))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selected, _ = selector.parse_known_args(argv)
    reader_name = "json" if getattr(selected, "json", False) else selected.format
    reader_cls = problem_type.readers[reader_name]

    parser = ArgumentParser(
        prog=prog,
        usage=usage,
        description=description or problem_type.description,
        epilog=_EPILOG,
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_pipeline_options(parser.add_argument_group("pipeline"), problem_type)
    for section, component in zip(_SECTIONS, _components(reader_cls, solver_cls, writer_cls)):
        component.register_arguments(parser.add_argument_group(f"{section} ({component.__name__})"))
    args = parser.parse_args(argv)
    if getattr(args, "json", False):
        warnings.warn(
            "[DEPRECATED] `-j`, `--json` is deprecated, please use --format json", UserWarning
        )
    args.format = reader_name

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
    problem: str,
    solver: str = "default",
    description: str | None = None,
) -> int:
    """Parse the command line and run the pipeline.

    Args:
        argv: Arguments to parse; ``None`` means ``sys.argv[1:]``.
        prog: Script name shown in the usage line and in error messages.
        problem: Problem type name, a key of ``PROBLEM_TYPES``.
        solver: Name of a solver registered for the problem type.
        description: Help description; defaults to the problem type's description.

    Returns:
        The exit code of ``Pipeline.run``.
    """
    pipeline, args = parse_args(
        argv, prog=prog, problem=problem, solver=solver, description=description
    )
    return pipeline.run(args)
