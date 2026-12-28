"""Tests of the solver parameters: the parameter file, and values that must reach the solver."""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib

import pytest

from biqbin.biqbin_module import default_parameters
from biqbin.config import load_parameters
from biqbin.logging import logger


@pytest.fixture
def built_in():
    """The built-in defaults without the time limit, which has its own option."""
    defaults = default_parameters()
    assert defaults.pop("time_limit") == 0
    return defaults


@pytest.fixture
def warnings_log(monkeypatch, caplog):
    monkeypatch.setattr(logger, "propagate", True)  # caplog listens on the root logger
    return caplog


# ------------------------------------------------------------------ parameter file and mapping


def test_parameter_file_format(tmp_path, built_in, warnings_log):
    path = tmp_path / "my_params"
    path.write_text(
        "# a comment = 3\n"
        "\n"
        "pent_iter\t=\t7\n"
        "  hept_iter=8 # trailing comment\n"
        "violated_TriIneq = 1e-3\n"
        "hep_iter = 9\n"
        "no equals sign\n"
        "time_limit = 60\n"
    )
    expected = {**built_in, "pent_iter": 7, "hept_iter": 8, "violated_TriIneq": 1e-3}
    assert load_parameters(str(path)) == expected

    messages = [record.getMessage() for record in warnings_log.records]
    assert len(messages) == 3
    for message, line, text in zip(messages, (6, 7, 8), ("'hep_iter'", "no equals sign", "-t")):
        assert f"parameter file '{path}', line {line}: " in message
        assert text in message


@pytest.mark.parametrize(
    "line",
    ["pent_iter = 5.7", "pent_iter =", "violated_TriIneq = nan"],
    ids=["fraction", "empty", "not-finite"],
)
def test_bad_value_in_parameter_file_names_the_line(tmp_path, line):
    path = tmp_path / "my_params"
    path.write_text(f"hept_iter = 8\n{line}\n")
    name = line.split()[0]
    with pytest.raises(ValueError, match=re.escape(f"'{path}', line 2: {name} must be ")):
        load_parameters(str(path))


def test_mapping_is_completed_and_checked(built_in):
    # An integer is a valid value of a float parameter.
    values = {"root": 1, "violated_TriIneq": 1}
    assert load_parameters(values) == {**built_in, **values}
    with pytest.raises(ValueError, match="pent_iter must be an integer"):
        load_parameters({"pent_iter": 5.0})


def test_booleans_in_a_mapping_become_integers(built_in):
    values = load_parameters({"root": True, "use_diff": False})
    assert values == {**built_in, "root": 1, "use_diff": 0}
    assert type(values["root"]) is type(values["use_diff"]) is int


def test_no_file_at_the_default_path_uses_the_built_in_defaults(monkeypatch, tmp_path, built_in):
    monkeypatch.chdir(tmp_path)
    assert load_parameters("params") == built_in


def test_shipped_parameter_file_equals_the_built_in_defaults(built_in, warnings_log):
    """One set of defaults: a run without a parameter file gives the results of the shipped one."""
    with open("params") as file:
        names = [line.split("=")[0].strip() for line in file]
    assert sorted(names) == sorted([*built_in, "time_limit"])
    assert load_parameters("params") == built_in
    assert not warnings_log.records


def test_shipped_config_file_lists_the_built_in_defaults(built_in):
    with open("params.toml", "rb") as file:
        table = tomllib.load(file)["solver"]["parameters"]
    del built_in["TriIneq"]  # an error in the table while adjust_TriIneq is 1
    assert table == built_in


# --------------------------------------------------------------------------- runs on 3 ranks


def mpi_run(*command):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
    )
    mpiexec = shutil.which("mpiexec") or "mpiexec"
    result = subprocess.run(
        ["timeout", "--kill-after=3s", "25s", mpiexec, "-n", "3", *command],
        env=env,
        capture_output=True,
        text=True,
        timeout=35,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("source", ["shipped-file", "own-file", "config-table"])
def test_root_parameter_stops_after_the_root_node(tmp_path, source):
    # The poor initial solution makes this small instance branch.
    instance = "tests/qubos/40/kcluster40_025_10_1.json"
    start = "tests/w_solution/kcluster40_025_10_1.json_initial_solution.json"
    params = tmp_path / "my_params"
    params.write_text("root = 1\n")
    config = tmp_path / "run.toml"
    config.write_text("[solver.parameters]\nroot = 1\n")
    options = {
        "shipped-file": [],
        "own-file": ["-p", str(params)],
        "config-table": ["--config", str(config)],
    }[source]
    output = tmp_path / "result.json"

    mpi_run(sys.executable, "biqbin_qubo.py", instance, "-s", start, "-o", str(output), *options)

    nodes = json.loads(output.read_text())["meta_data"]["eval_bab_nodes"]
    assert nodes > 1 if source == "shipped-file" else nodes == 1


def test_solve_ends_when_all_iteration_limits_are_zero(tmp_path):
    # With this poor initial solution the root node is not pruned before the cutting-plane loop.
    instance = "tests/qubos/40/kcluster40_025_10_1.json"
    start = "tests/w_solution/kcluster40_025_10_1.json_initial_solution.json"
    params = tmp_path / "my_params"
    params.write_text(
        "max_outer_iter = 0\nextra_iter = 0\ntriag_iter = 0\npent_iter = 0\nhept_iter = 0\n"
        "root = 1\n"
    )
    output = tmp_path / "result.json"
    options = ["-s", start, "-o", str(output), "-p", str(params)]

    mpi_run(sys.executable, "biqbin_qubo.py", instance, *options)

    assert json.loads(output.read_text())["meta_data"]["eval_bab_nodes"] == 1


def test_native_output_file_lists_the_parameters(tmp_path):
    graph = tmp_path / "graph"  # the output file is written next to it
    shutil.copy("tests/rudy/g05_60.0", graph)
    params = tmp_path / "my_params"
    params.write_text("pent_iter = 7\nroot = 1\n")

    mpi_run("./biqbin_executable", str(graph), str(params))

    _, found, text = (tmp_path / "graph.output").read_text().partition("BiqBin parameters:\n")
    assert found
    printed = [line.split() for line in text.splitlines()[:20]]
    expected = {**default_parameters(), "pent_iter": 7, "root": 1, "TriIneq": 600}
    assert {name: float(value) for name, _, value in printed} == expected
