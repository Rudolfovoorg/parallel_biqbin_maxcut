"""Exercise the version gate without importing BiqBin or creating Git commits."""

import subprocess
from types import SimpleNamespace

import pytest

from scripts import check_version


@pytest.mark.parametrize(
    "version,expected", [("0.0.0", (0, 0, 0)), ("3.0.10", (3, 0, 10)), ("10.2.3", (10, 2, 3))]
)
def test_read_version_without_executing_module(version, expected):
    source = f"import unavailable_native_extension\nraise RuntimeError('must not run')\n__version__ = {version!r}\n"
    assert check_version.read_version(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "other_version = '3.0.0'",
        "__version__ = '3.0.0'\n__version__ = '3.0.1'",
        "__version__ = get_version()",
        "__version__ = 3",
        "__version__ = '3.0'",
        "__version__ = '3.0.0.1'",
        "__version__ = 'v3.0.0'",
        "__version__ = '03.0.0'",
        "__version__ = '3.-1.0'",
        "__version__ = '3.0.0-rc.1'",
        "__version__ = ",
    ],
)
def test_read_version_rejects_missing_ambiguous_or_malformed_versions(source):
    with pytest.raises((ValueError, SyntaxError)):
        check_version.read_version(source)


@pytest.fixture
def version_files(tmp_path, monkeypatch):
    monkeypatch.setattr(check_version, "ROOT", tmp_path)
    path = tmp_path / check_version.VERSION_FILE
    path.parent.mkdir()

    def write(base_source, current_source):
        path.write_text(current_source)
        monkeypatch.setattr(
            check_version.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(stdout=base_source),
        )

    return write


@pytest.mark.parametrize(
    "base,current,exit_code",
    [
        ("2.0.5", "3.0.0", 0),
        ("3.0.0", "3.0.1", 0),
        ("3.0.9", "3.0.10", 0),
        ("3.9.9", "3.10.0", 0),
        ("3.99.99", "4.0.0", 0),
        ("3.0.0", "3.0.0", 1),
        ("3.0.10", "3.0.9", 1),
        ("3.1.0", "3.0.99", 1),
        ("3.0.0", "2.99.99", 1),
    ],
)
def test_version_gate_compares_numerically(version_files, capsys, base, current, exit_code):
    version_files(f"__version__ = {base!r}", f"__version__ = {current!r}")
    assert check_version.main(["target-revision"]) == exit_code
    captured = capsys.readouterr()
    if exit_code:
        assert f"Version must increase: base={base}, current={current}" in captured.err
    else:
        assert f"Version increased: {base} -> {current}" in captured.out


@pytest.mark.parametrize("invalid_side", ["base", "current"])
def test_version_gate_fails_on_invalid_version(version_files, capsys, invalid_side):
    valid, invalid = "__version__ = '3.0.0'", "__version__ = 'invalid'"
    version_files(
        invalid if invalid_side == "base" else valid,
        invalid if invalid_side == "current" else valid,
    )
    assert check_version.main(["target-revision"]) == 1
    assert "MAJOR.MINOR.PATCH" in capsys.readouterr().err


def test_version_gate_fails_if_base_revision_is_unavailable(version_files, monkeypatch, capsys):
    version_files("__version__ = '2.0.5'", "__version__ = '3.0.0'")

    def missing_base(command, **kwargs):
        raise subprocess.CalledProcessError(128, command, stderr="target revision unavailable")

    monkeypatch.setattr(check_version.subprocess, "run", missing_base)
    assert check_version.main(["missing-revision"]) == 1
    assert "target revision unavailable" in capsys.readouterr().err


def test_version_gate_fails_if_current_version_file_is_missing(version_files, capsys):
    version_files("__version__ = '2.0.5'", "__version__ = '3.0.0'")
    (check_version.ROOT / check_version.VERSION_FILE).unlink()
    assert check_version.main(["target-revision"]) == 1
    assert "Version check failed" in capsys.readouterr().err
