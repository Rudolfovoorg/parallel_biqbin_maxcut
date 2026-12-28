from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def make_problem():
    from biqbin import ProblemMaxCut

    A = np.array(
        [
            [0, 1, 1, 0, 1],
            [1, 0, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [0, 1, 1, 0, 1],
            [1, 0, 1, 1, 0],
        ],
        dtype=np.float64,
    )

    return ProblemMaxCut(A, problem_name="mpi_failure_case")


def write_marker(log_dir: Path, case: str, rank: int, marker: str) -> None:
    """
    Write a small marker file before intentionally failing.

    The fsync is deliberate: MPI_Abort or native crashes can kill the process
    immediately after this point.
    """
    log_dir.mkdir(parents=True, exist_ok=True)

    path = log_dir / f"{case}.rank{rank}.{marker}.marker"

    with path.open("w", encoding="utf-8") as f:
        f.write(marker + "\n")
        f.flush()
        os.fsync(f.fileno())

    # Also print it for easier manual debugging.
    print(marker, flush=True)


def solver_class_for(case: str, log_dir: Path):
    from biqbin import MaxCutSolver
    from biqbin.biqbin_module import abort_mpi

    class BaseSolver(MaxCutSolver):
        def mark(self, marker: str) -> None:
            write_marker(log_dir, case, self.rank, marker)

        def good_sdp_bound(self, node, P0, P) -> float:
            self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
            return 1.0e9

    # ------------------------------------------------------------------
    # Explicit abort and raw Python callback exception tests.
    # ------------------------------------------------------------------

    if case == "callback_abort_rank0":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_CALLBACK_ABORT_RANK0")
                    abort_mpi(10)
                    raise SystemExit(10)

                return self.good_sdp_bound(node, P0, P)

        return Solver

    if case == "callback_exception_rank0":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_CALLBACK_EXCEPTION_RANK0")
                    raise RuntimeError("BIQBIN_TEST_CALLBACK_EXCEPTION_RANK0")

                return self.good_sdp_bound(node, P0, P)

        return Solver

    # ------------------------------------------------------------------
    # Exception handling at each Python callback boundary.
    # ------------------------------------------------------------------

    if case == "initial_sdp_exception_rank0":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_INITIAL_SDP_EXCEPTION_RANK0")
                    raise RuntimeError("BIQBIN_TEST_INITIAL_SDP_EXCEPTION_RANK0")

                return self.good_sdp_bound(node, P0, P)

        return Solver

    if case == "sdp_exception_rank0":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_SDP_EXCEPTION_RANK0")
                    raise RuntimeError("BIQBIN_TEST_SDP_EXCEPTION_RANK0")

                return self.good_sdp_bound(node, P0, P)

        return Solver

    if case == "initial_heuristic_exception_rank0":

        class Solver(BaseSolver):  # type: ignore
            def initial_heuristic(self, L, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_INITIAL_HEURISTIC_EXCEPTION_RANK0")
                    raise RuntimeError("BIQBIN_TEST_INITIAL_HEURISTIC_EXCEPTION_RANK0")

                P = kwargs["P"]
                return np.zeros(P.n - self._MC_OFFSET, dtype=np.int32)

        return Solver

    if case == "heuristic_exception_rank0":

        class Solver(BaseSolver):  # type: ignore
            def heuristic(self, L, *args, **kwargs):
                if self.rank == 0:
                    self.mark("BIQBIN_TEST_HEURISTIC_EXCEPTION_RANK0")
                    raise RuntimeError("BIQBIN_TEST_HEURISTIC_EXCEPTION_RANK0")

                P = kwargs["P"]
                return np.zeros(P.n - self._MC_OFFSET, dtype=np.int32)

        return Solver

    # ------------------------------------------------------------------
    # Initial SDP return-value validation.
    # ------------------------------------------------------------------

    if case == "initial_sdp_returns_invalid_bound":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_SDP_RETURNS_INVALID_BOUND")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return -10.0

        return Solver

    if case == "initial_sdp_returns_nan":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_SDP_RETURNS_NAN")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return float("nan")

        return Solver

    if case == "initial_sdp_returns_inf":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_SDP_RETURNS_INF")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return float("inf")

        return Solver

    if case == "initial_sdp_missing_primal":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_SDP_MISSING_PRIMAL")
                return 1.0e9

        return Solver

    # ------------------------------------------------------------------
    # Non-initial SDP return-value validation.
    # ------------------------------------------------------------------

    if case == "sdp_returns_nan":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_RETURNS_NAN")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return float("nan")

        return Solver

    if case == "sdp_returns_inf":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_RETURNS_INF")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return float("inf")

        return Solver

    if case == "sdp_returns_none":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):  # type:ignore
                self.mark("BIQBIN_TEST_SDP_RETURNS_NONE")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return None

        return Solver

    if case == "sdp_returns_string":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):  # type:ignore
                self.mark("BIQBIN_TEST_SDP_RETURNS_STRING")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return "not-a-bound"

        return Solver

    if case == "sdp_returns_array":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):  # type:ignore
                self.mark("BIQBIN_TEST_SDP_RETURNS_ARRAY")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return np.array([1.0], dtype=np.float64)

        return Solver

    if case == "sdp_rank1_rank2_returns_invalid_bound":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                if self.rank in (1, 2):
                    self.mark("BIQBIN_TEST_RANK1_RANK2_SDP_RETURNS_INVALID_BOUND")
                    self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                    return -10.0

                return self.good_sdp_bound(node, P0, P)

        return Solver

    # ------------------------------------------------------------------
    # SDP primal-solution validation.
    # ------------------------------------------------------------------

    if case == "sdp_wrong_primal_shape":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_WRONG_PRIMAL_SHAPE")
                self.set_sdp_primal_solution(np.eye(P.n + 1, dtype=np.float64))
                return 1.0e9

        return Solver

    if case == "sdp_missing_primal":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_MISSING_PRIMAL")
                return 1.0e9

        return Solver

    if case == "sdp_primal_contains_nan":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_PRIMAL_CONTAINS_NAN")

                X = np.eye(P.n, dtype=np.float64)
                X[0, 0] = np.nan

                self.set_sdp_primal_solution(X)
                return 1.0e9

        return Solver

    if case == "sdp_primal_contains_inf":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_PRIMAL_CONTAINS_INF")

                X = np.eye(P.n, dtype=np.float64)
                X[0, 0] = np.inf

                self.set_sdp_primal_solution(X)
                return 1.0e9

        return Solver

    if case == "sdp_primal_out_of_range":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_PRIMAL_OUT_OF_RANGE")

                X = np.eye(P.n, dtype=np.float64)
                X[0, 1] = 2.0
                X[1, 0] = 2.0

                self.set_sdp_primal_solution(X)
                return 1.0e9

        return Solver

    if case == "sdp_primal_not_2d":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_PRIMAL_NOT_2D")

                X = np.ones(P.n, dtype=np.float64)

                self.set_sdp_primal_solution(X)
                return 1.0e9

        return Solver

    if case == "sdp_primal_non_square":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_PRIMAL_NON_SQUARE")

                X = np.eye(P.n, P.n + 1, dtype=np.float64)

                self.set_sdp_primal_solution(X)
                return 1.0e9

        return Solver

    # ------------------------------------------------------------------
    # Heuristic solution validation.
    # ------------------------------------------------------------------

    if case == "heuristic_wrong_length":

        class Solver(BaseSolver):  # type: ignore
            def heuristic(self, L, *args, **kwargs):
                self.mark("BIQBIN_TEST_HEURISTIC_WRONG_LENGTH")

                P = kwargs["P"]
                return np.zeros(P.n - self._MC_OFFSET - 1, dtype=np.int32)

        return Solver

    if case == "heuristic_non_binary01_vector":

        class Solver(BaseSolver):  # type: ignore
            def heuristic(self, L, *args, **kwargs):
                self.mark("BIQBIN_TEST_HEURISTIC_NON_BINARY01_VECTOR")

                P = kwargs["P"]

                # Integer dtype, invalid value.
                return np.full(P.n - self._MC_OFFSET, 2, dtype=np.int32)

        return Solver

    # ------------------------------------------------------------------
    # Initial heuristic validation.
    # ------------------------------------------------------------------

    if case == "initial_heuristic_wrong_length":

        class Solver(BaseSolver):  # type: ignore
            def initial_heuristic(self, L, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_HEURISTIC_WRONG_LENGTH")

                P = kwargs["P"]
                return np.zeros(P.n - self._MC_OFFSET - 1, dtype=np.int32)

        return Solver

    if case == "initial_heuristic_non_binary01_vector":

        class Solver(BaseSolver):  # type: ignore
            def initial_heuristic(self, L, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_HEURISTIC_NON_BINARY01_VECTOR")

                P = kwargs["P"]

                # Integer dtype, invalid value.
                return np.full(P.n - self._MC_OFFSET, 2, dtype=np.int32)

        return Solver

    # ------------------------------------------------------------------
    # Optional read-only native view tests.
    #
    # Keep these only if Problem/BabNode arrays are supposed to be read-only.
    # ------------------------------------------------------------------

    if case == "callback_mutates_problem_matrix":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_MUTATE_PROBLEM_MATRIX")

                P.L[0, 0] = 123.0

                return self.good_sdp_bound(node, P0, P)

        return Solver

    if case == "callback_mutates_node_solution":

        class Solver(BaseSolver):  # type: ignore
            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_MUTATE_NODE_SOLUTION")

                node.sol.x[0] = 1

                return self.good_sdp_bound(node, P0, P)

        return Solver

    if case == "sdp_bound_below_heuristic":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                return self.good_sdp_bound(node, P0, P)

            def sdp_bound(self, node, P0, P, *args, **kwargs):
                self.mark("BIQBIN_TEST_SDP_BOUND_BELOW_HEURISTIC")
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return -1.0e9

            def heuristic(self, L, *args, **kwargs):
                P = kwargs["P"]
                return np.zeros(
                    P.n - self._MC_OFFSET,
                    dtype=np.int32,
                )

        return Solver

    if case == "initial_sdp_bound_below_heuristic":

        class Solver(BaseSolver):  # type: ignore
            def initial_sdp_bound(self, node, P0, P, *args, **kwargs):
                self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
                return 1

            def initial_heuristic(self, L, *args, **kwargs):
                P = kwargs["P"]
                return np.zeros(
                    P.n - self._MC_OFFSET,
                    dtype=np.int32,
                )

            def sdp_bound(self, node, P0, P, *args, **kwargs):
                return self.good_sdp_bound(node, P0, P)

            def heuristic(self, L, *args, **kwargs):
                self.mark("BIQBIN_TEST_INITIAL_SDP_BOUND_BELOW_HEURISTIC")
                node = kwargs["node"]
                P = kwargs["P"]

                fixed = node.sol.x[node.xfixed != 0]
                value = 1 - fixed[0] if fixed.size else 1

                return np.full(
                    P.n - self._MC_OFFSET,
                    value,
                    dtype=np.int32,
                )

        return Solver

    raise ValueError(f"unknown failure case: {case}")


def run_repeated_solve_case(case: str, log_dir: Path) -> None:
    from biqbin import (
        BQPFromBQPFile,
        BQPSolver,
        MaxCutSolver,
        ProblemQubo,
        QUBOSolver,
        get_rank,
    )
    from biqbin.biqbin_module import reduce_sum_mpi, run

    rank = get_rank()
    # Capture native fprintf(stderr, ...) directly: MPI_Abort can stop the
    # launcher before it forwards a rank's final diagnostic.
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"rank-{rank}.stderr.log").open("w") as stderr:
        os.dup2(stderr.fileno(), 2)

    problem = ProblemQubo(np.diag([-2, 3]), 0, "first_solve", True)
    solver = QUBOSolver(problem)
    result = solver.compute()
    if rank == 0:
        assert result.solution["computed_val"] == -2
        assert result.solution["x"] == [1, 0]
    else:
        assert result is None

    write_marker(log_dir, case, rank, "BIQBIN_TEST_FIRST_SOLVE_COMPLETED")
    # These tests launch all ranks locally. A reduction is not a barrier, so
    # wait for the shared markers before any rank can abort the job.
    deadline = time.monotonic() + 10
    while len(list(log_dir.glob("*.BIQBIN_TEST_FIRST_SOLVE_COMPLETED.marker"))) != 3:
        if time.monotonic() >= deadline:
            raise TimeoutError("Not all ranks completed the first solve")
        time.sleep(0.01)

    if case == "repeat_same_solver":
        solver.compute()
    elif case == "repeat_new_solver":
        second = ProblemQubo(np.diag([3, -2]), 0, "second_solve", True)
        QUBOSolver(second).compute()
    elif case == "repeat_maxcut_solver":
        MaxCutSolver(make_problem()).compute()
    elif case == "repeat_bqp_solver":
        second = BQPFromBQPFile("tests/bqp/test_bqp.data").read()
        BQPSolver(second, params="params").compute()
    elif case == "repeat_native_run":
        run(problem.maxcut_adjacency_matrix, {})
    elif case == "repeat_rank0_only":
        if rank == 0:
            solver.compute()
        else:
            # Rejection on one rank must terminate workers waiting in MPI.
            while True:
                reduce_sum_mpi(1)
    else:
        raise ValueError(f"unknown repeated-solve case: {case}")


def run_callback_ownership_case(case: str, log_dir: Path) -> None:
    from biqbin import MaxCutSolver, ProblemMaxCut, get_rank
    from biqbin.biqbin_module import reduce_sum_mpi

    active = MaxCutSolver(make_problem())
    # A differently sized unused solver must not supply callbacks to active.
    unused = MaxCutSolver(ProblemMaxCut(np.ones((3, 3)) - np.eye(3), "unused"))
    result = active.compute()
    assert unused.bab_node_evaluation_call_count == 0
    assert unused.sdp_bound_call_count == 0
    assert unused.heuristic_call_count == 0
    calls = reduce_sum_mpi(active.bab_node_evaluation_call_count)
    if get_rank() == 0:
        assert calls > 0
        x = np.asarray(result.solution["x"])
        adjacency = active.problem.maxcut_adjacency_matrix
        assert x.shape == (adjacency.shape[0],)
        assert np.all((x == 0) | (x == 1))
        cut = np.triu(adjacency, 1)[x[:, None] != x[None, :]].sum()
        assert result.solution["computed_val"] == cut == 6
    write_marker(log_dir, case, get_rank(), "BIQBIN_TEST_CALLBACK_OWNER_PASSED")


def run_parameter_mistake_case(case: str, log_dir: Path) -> None:
    from biqbin import ProblemQubo, QUBOSolver, get_rank
    from biqbin.biqbin_module import run
    from biqbin.pipeline import main as pipeline_main

    # Native diagnostics are read from here: MPI_Abort can stop the launcher before it forwards them.
    with (log_dir / f"rank-{get_rank()}.stderr.log").open("w") as stderr:
        os.dup2(stderr.fileno(), 2)

    missing = str(log_dir / "missing_params")
    if case == "params_missing_file_cli":
        instance = "tests/custom_solvers_results/small_example_qubo.json"
        pipeline_main([instance, "-p", missing], prog="biqbin_qubo.py", problem="qubo")
    elif case == "params_missing_file_script":
        QUBOSolver(ProblemQubo(np.diag([-2, 3]), 0, "missing_params", True), params=missing)
    else:
        values = {
            "params_native_unknown_name": {"hep_iter": 5},
            "params_native_wrong_type": {"hept_iter": 5.7},
        }[case]
        run(make_problem().maxcut_adjacency_matrix, values)


def run_parameter_values_case(case: str, log_dir: Path) -> None:
    from biqbin import MaxCutSolver, get_rank

    class SlowRootSolver(MaxCutSolver):
        def initial_sdp_bound(self, node, P0, P, *args, **kwargs) -> float:
            time.sleep(1.1)
            self.set_sdp_primal_solution(np.eye(P.n, dtype=np.float64))
            return 1.0e9  # never prunes the root node

    params = {"root": 1}
    if case == "parameter_values_differ" and get_rank() != 0:
        params = {"root": 0, "use_diff": 0}
    result = SlowRootSolver(make_problem(), params=params, time_limit=1).solve()
    if get_rank() == 0:
        assert result["meta_data"]["eval_bab_nodes"] == 1
        assert result["meta_data"]["time_limit_reached"]
    write_marker(log_dir, case, get_rank(), "BIQBIN_TEST_PARAMETER_VALUES_PASSED")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()

    log_dir = Path(args.log_dir)

    import biqbin

    biqbin.init()

    if args.case == "callback_ownership":
        run_callback_ownership_case(args.case, log_dir)
        return 0
    if args.case.startswith("parameter_values"):
        run_parameter_values_case(args.case, log_dir)
        return 0
    if args.case.startswith("params_"):
        run_parameter_mistake_case(args.case, log_dir)
        return 0
    if args.case.startswith("repeat_"):
        run_repeated_solve_case(args.case, log_dir)
    else:
        problem = make_problem()
        Solver = solver_class_for(args.case, log_dir)

        solver = Solver(problem=problem)
        solver.compute()

    print(f"UNEXPECTED_SUCCESS:{args.case}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
