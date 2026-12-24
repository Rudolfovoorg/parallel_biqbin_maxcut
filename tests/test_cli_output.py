"""Exercise output naming through real MPI CLI runs and real JSON writers."""

import json
import os
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "script,instance,section",
    [
        ("biqbin_maxcut.py", "tests/rudy/g05_60.0.json", "maxcut"),
        ("biqbin_qubo.py", "tests/custom_solvers_results/small_example_qubo.json", "qubo"),
        ("biqbin_bqp.py", "tests/bqp/test_bqp.data", "bqp"),
    ],
)
def test_cli_overwrite_and_numbered_output(tmp_path, script, instance, section):
    output = tmp_path / "result.json"
    numbered = tmp_path / "result_1.json"
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    command = [
        "timeout",
        "--kill-after=3s",
        "25s",
        shutil.which("mpiexec") or "mpiexec",
        "-n",
        "3",
        sys.executable,
        script,
        instance,
        "-o",
        str(output),
    ]

    def run(*flags):
        result = subprocess.run(
            command + list(flags), env=env, capture_output=True, text=True, timeout=35
        )
        assert result.returncode == 0, result.stdout + result.stderr
        # All three unscaled problem types record an explicit scale of one.
        saved = json.loads(output.read_text())
        assert saved["meta_data"]["parameters"]["objective_scale"] == 1
        assert "gcd" in saved["meta_data"]["parameters"]

    run()
    original = output.read_bytes()
    assert section in json.loads(original)
    run()
    assert output.read_bytes() == original
    assert section in json.loads(numbered.read_text())
    numbered_before = numbered.read_bytes()
    output.write_text("replace this sentinel")
    run("--overwrite")
    assert section in json.loads(output.read_text())
    assert numbered.read_bytes() == numbered_before
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["result.json", "result_1.json"]


def test_custom_components_through_general_command(tmp_path):  # AC-C1
    instance = "tests/custom_solvers_results/small_example_qubo.json"
    output = tmp_path / "result.json"
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    command = [
        "timeout",
        "--kill-after=3s",
        "25s",
        shutil.which("mpiexec") or "mpiexec",
        "-n",
        "3",
        sys.executable,
        "-m",
        "biqbin",
        "--problem",
        "qubo",
        "--format",
        "biqbin:QuboFromJson",
        "--solv",
        "tests.biqbin_custom_solvers:TestTrackerSolver",
        "--writer",
        "biqbin:QuboSolutionToJson",
        "--test-case",
        "3",
        instance,
        "-o",
        str(output),
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr

    saved = json.loads(output.read_text())
    expected_path = instance.replace(".json", "_test_case_3.json-expected_output.json")
    with open(expected_path) as f:
        expected = json.load(f)
    assert {"qubo", "maxcut", "meta_data"} <= saved.keys()
    assert saved["qubo"]["computed_val"] == expected["qubo"]["computed_val"]
    calls, expected_calls = (
        data["meta_data"]["custom_solver_tests"]["root_heuristic_calls"]
        for data in (saved, expected)
    )
    assert calls == expected_calls


def test_run_described_in_config_file(tmp_path):  # AC-F1
    instance = "tests/custom_solvers_results/small_example_qubo.json"
    output = tmp_path / "result.json"
    output.write_text("sentinel")
    config = tmp_path / "run.toml"
    config.write_text(
        f"""
[pipeline]
problem = "qubo"
solver = "tests.biqbin_custom_solvers:TestTrackerSolver"
[solver]
test-case = 3
[writer]
output = "{output}"
overwrite = true
"""
    )
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    command = [
        "timeout",
        "--kill-after=3s",
        "25s",
        shutil.which("mpiexec") or "mpiexec",
        "-n",
        "3",
        sys.executable,
        "-m",
        "biqbin",
        "--config",
        str(config),
        instance,
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr

    assert [p.name for p in tmp_path.glob("*.json")] == ["result.json"]
    saved = json.loads(output.read_text())
    expected_path = instance.replace(".json", "_test_case_3.json-expected_output.json")
    with open(expected_path) as f:
        expected = json.load(f)
    assert saved["qubo"]["computed_val"] == expected["qubo"]["computed_val"]
    calls, expected_calls = (
        data["meta_data"]["custom_solver_tests"]["root_heuristic_calls"]
        for data in (saved, expected)
    )
    assert calls == expected_calls
