"""Command-line entry point for QUBO problems with a D-Wave simulated annealing heuristic."""

from argparse import SUPPRESS, ArgumentParser, Namespace
from collections.abc import Mapping
from typing import Self

import numpy as np
from dwave.samplers import SimulatedAnnealingSampler
from numpy import typing as npt

from biqbin import ProblemQubo, QUBOSolver
from biqbin.arguments import DeprecatedVerbosity
from biqbin.pipeline import main, register_solver


class QuboDwaveSampler(QUBOSolver):
    def __init__(
        self,
        problem,
        params: str | Mapping[str, int | float],
        time_limit: int,
        initial_estimate: np.ndarray | None,
        collect_heuristic_root_data: bool,
        collect_sdp_bound_root_data: bool,
        sampler,
        **sampler_kwargs,
    ):
        super().__init__(
            problem,
            params,
            time_limit,
            initial_estimate,
            collect_heuristic_root_data,
            collect_sdp_bound_root_data,
        )
        self.sampler = sampler
        self.sampler_kwargs = sampler_kwargs

    @classmethod
    def register_arguments(cls, parser: ArgumentParser) -> None:
        """Add the solver options and the hidden, deprecated ``-d`` and ``-i`` flags.

        Args:
            parser: Parser or argument group to add the options to.
        """
        super().register_arguments(parser)
        parser.add_argument(
            "-d",
            "--debug",
            action=DeprecatedVerbosity,
            dest="verbose_floor",
            const=2,
            replacement="-vv",
            help=SUPPRESS,
        )
        parser.add_argument(
            "-i",
            "--info",
            action=DeprecatedVerbosity,
            dest="verbose_floor",
            const=1,
            replacement="-v",
            help=SUPPRESS,
        )

    @classmethod
    def from_args(cls, args: Namespace, problem: ProblemQubo, **kwargs) -> Self:
        """Build the solver with a simulated annealing sampler that takes 10 reads per call.

        Args:
            args: Parsed command-line arguments.
            problem: Problem to solve.
            **kwargs: Constructor arguments that a subclass adds, or its own ``sampler`` and
                ``num_reads``. An override passes them to ``super().from_args``.

        Returns:
            The solver instance.
        """
        kwargs = {"sampler": SimulatedAnnealingSampler(), "num_reads": 10, **kwargs}
        return super().from_args(args, problem, **kwargs)

    def heuristic(self, L: np.ndarray, **kwargs) -> npt.ArrayLike:
        """Heuristc with D-Waves simulated annealing sampler

        Args:
            L (np.ndarray): Subproblem Laplacean matrix

        Returns:
            np.ndarray: Solution [0, 1] binary vector of size L.shape[0] - 1
        """
        x = np.array(
            list(
                self.sampler.sample_qubo(-L[:-1, :-1], **self.sampler_kwargs).first.sample.values()
            ),
            dtype=np.int32,
        )
        return x


if __name__ == "__main__":
    register_solver("qubo", "dwave-sa", QuboDwaveSampler)
    raise SystemExit(
        main(
            prog="biqbin_heuristic.py",
            problem="qubo",
            solver="dwave-sa",
            description="Biqbin QUBO solver with DWave heuristic",
        )
    )
