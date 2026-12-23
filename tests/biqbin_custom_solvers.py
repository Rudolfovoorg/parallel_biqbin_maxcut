from argparse import ArgumentParser, Namespace
from typing import Self

import numpy as np
import numpy.typing as npt

from biqbin import ProblemQubo, QUBOSolver
from biqbin.biqbin_module import BabNode, Problem, reduce_sum_mpi
from biqbin.pipeline import main, register_solver

"""
Bellow are mix-and-match classes built for testing purposes.

- Custom initial_sdp_bound returns 1000.
- Custom sdp_bound returns 1e15 and will explore the entire B&B tree.
- Custom initial_heuristic returns an all ones vector.
- Custom heuristic returns an all zero vector.
- Custom SDP primal solution matrix is set to identity matrix.
"""


class TestTrackerSolver(QUBOSolver):
    __test__ = False  # not a pytest test class

    def __init__(
        self,
        problem: ProblemQubo,
        params: str = "params",
        time_limit: int = 0,
        initial_estimate: np.ndarray | None = None,
        collect_heuristic_root_data: bool = False,
        collect_sdp_bound_root_data: bool = False,
    ):
        super().__init__(
            problem,
            params,
            time_limit,
            initial_estimate,
            collect_heuristic_root_data,
            collect_sdp_bound_root_data,
        )

        # Call counts of custom methods
        self.custom_root_sdp_call_count = 0
        self.custom_sdp_call_count = 0
        self.custom_root_heuristic_call_count = 0
        self.custom_heuristic_call_count = 0

    @classmethod
    def register_arguments(cls, parser: ArgumentParser) -> None:
        """Add the solver options and ``--test-case``.

        Args:
            parser: Parser or argument group to add the options to.
        """
        super().register_arguments(parser)
        parser.add_argument(
            "--test-case", type=int, choices=range(len(CUSTOM_CONFIGS)), help="Custom solvers"
        )

    @classmethod
    def from_args(cls, args: Namespace, problem: ProblemQubo, **kwargs) -> Self:
        """Install the callbacks of ``args.test_case`` on the class, then build the solver.

        The constructor binds the callbacks, so they must be installed first, on every MPI rank.

        Args:
            args: Parsed command-line arguments.
            problem: Problem to solve.
            **kwargs: Extra keyword arguments forwarded to the constructor.

        Returns:
            The solver instance.
        """
        configure_solver(args.test_case)
        return super().from_args(args, problem, **kwargs)

    def _update_result_dict(self, raw_result: dict) -> dict | None:
        updated_results = super()._update_result_dict(raw_result)
        self.custom_sdp_call_count = reduce_sum_mpi(self.custom_sdp_call_count)
        self.custom_heuristic_call_count = reduce_sum_mpi(self.custom_heuristic_call_count)
        if updated_results:
            updated_results["meta_data"]["custom_solver_tests"] = {
                "root_sdp_calls": self.custom_root_sdp_call_count,
                "sdp_calls": self.custom_sdp_call_count,
                "root_heuristic_calls": self.custom_root_heuristic_call_count,
                "heuristic_calls": self.custom_heuristic_call_count,
            }
        return updated_results


# custom to initial
def custom_initial_sdp_bound(
    self, node: BabNode, P0: Problem, P: Problem, *args, **kwargs
) -> float:
    """Custom SDP bound routine on root B&B node.

    Before returning we call ``set_sdp_primal_solution`` passing in a
    PSD matrix of the same size as subproblem Laplacean (P.L).
    """
    self.custom_root_sdp_call_count += 1

    # P0.L and P.L are of the same shape on the root node
    X = np.identity(P0.n)
    self.set_sdp_primal_solution(X)

    sdp_value: float = 1000
    return sdp_value


def custom_sdp_bound(self, node: BabNode, P0: Problem, P: Problem, *args, **kwargs) -> float:
    """Custom SDP bound routine.

    Before returning we call ``set_sdp_primal_solution`` passing in a
    PSD matrix of the same size as subproblem Laplacean (P.L).
    """
    self.custom_sdp_call_count += 1

    # P0.L and P.L are of the same shape on the root node
    X = np.identity(P.n)
    self.set_sdp_primal_solution(X)

    sdp_value: float = 1e15
    return sdp_value


# custom to initual
def custom_initial_heuristic(self, L: np.ndarray, *args, **kwargs) -> npt.NDArray[np.int32]:
    """Custom heuristic on root B&B nodes.

    If ``initial_heuristic`` is not overwritten, this function will also be used on the root node.
    """
    self.custom_root_heuristic_call_count += 1
    x: npt.ArrayLike = np.ones(kwargs["P"].n - 1, dtype=np.int32)
    return x


def custom_heuristic(self, L: np.ndarray, *args, **kwargs) -> npt.NDArray[np.int32]:
    """Custom heuristic on non-root B&B nodes.

    If ``initial_heuristic`` is not overwritten, this function will also be used on the root node.
    """
    self.custom_heuristic_call_count += 1
    x: npt.ArrayLike = np.zeros(kwargs["P"].n - 1, dtype=np.int32)
    return x


CUSTOM_CONFIGS = [
    (None, None, None, custom_initial_sdp_bound),
    (None, None, custom_sdp_bound, None),
    (None, None, custom_sdp_bound, custom_initial_sdp_bound),
    (None, custom_initial_heuristic, None, None),
    (None, custom_initial_heuristic, None, custom_initial_sdp_bound),
    (None, custom_initial_heuristic, custom_sdp_bound, None),
    (None, custom_initial_heuristic, custom_sdp_bound, custom_initial_sdp_bound),
    (custom_heuristic, None, None, None),
    (custom_heuristic, None, None, custom_initial_sdp_bound),
    (custom_heuristic, None, custom_sdp_bound, None),
    (custom_heuristic, None, custom_sdp_bound, custom_initial_sdp_bound),
    (custom_heuristic, custom_initial_heuristic, None, None),
    (custom_heuristic, custom_initial_heuristic, None, custom_initial_sdp_bound),
    (custom_heuristic, custom_initial_heuristic, custom_sdp_bound, None),
    (custom_heuristic, custom_initial_heuristic, custom_sdp_bound, custom_initial_sdp_bound),
]


def configure_solver(index: int):
    (heur, root_heur, sdp, initial_sdp) = CUSTOM_CONFIGS[index]
    if heur:
        TestTrackerSolver.heuristic = heur
    if root_heur:
        TestTrackerSolver.initial_heuristic = root_heur
    if sdp:
        TestTrackerSolver.sdp_bound = sdp
    if initial_sdp:
        TestTrackerSolver.initial_sdp_bound = initial_sdp


if __name__ == "__main__":
    register_solver("qubo", "test-tracker", TestTrackerSolver)
    raise SystemExit(
        main(
            prog="biqbin_custom_solvers.py",
            problem="qubo",
            solver="test-tracker",
            description="Biqbin Custom solver",
        )
    )
