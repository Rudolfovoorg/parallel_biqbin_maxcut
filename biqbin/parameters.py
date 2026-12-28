"""Solver parameters: read them from a parameter file and check given values.

The names, types and defaults come from ``biqbin_module.default_parameters``.
"""

import sys
from collections.abc import Mapping

from biqbin.biqbin_module import default_parameters
from biqbin.logging import logger

_DEFAULT_PATH = "params"
_MAX_INT = 2**31 - 1  # the solver stores integer parameters in a C int


def _check_value(name: str, value: object, kind: type) -> None:
    if kind is int:
        maximum = 1 if name == "branchingStrategy" else _MAX_INT
        valid = isinstance(value, int) and 0 <= value <= maximum
        expected = "0 or 1" if maximum == 1 else f"an integer from 0 to {maximum}"
    else:
        valid = isinstance(value, (int, float)) and 0 <= value <= sys.float_info.max
        expected = "a finite number, 0 or more"
    if isinstance(value, bool) or not valid:
        raise ValueError(f"{name} must be {expected}, got {value!r}")


def check_parameters(values: Mapping[str, int | float]) -> None:
    """Check the names, types and range of solver parameters.

    Args:
        values: Parameter values by name.

    Raises:
        ValueError: If a name is unknown or is ``time_limit``, or a value does not fit.
    """
    defaults = default_parameters()
    del defaults["time_limit"]
    for name, value in values.items():
        if name == "time_limit":
            raise ValueError(
                "time_limit is not accepted here; use [solver] time in a config file, "
                "-t on the command line or the solver's time_limit argument"
            )
        if name not in defaults:
            raise ValueError(f"unknown solver parameter {name!r}; valid: {', '.join(defaults)}")
        _check_value(name, value, type(defaults[name]))


def _read_file(path: str, log: bool) -> dict[str, int | float]:
    """The values that a parameter file gives, without ``time_limit``."""

    def warn(number: int, message: str) -> None:
        if log:
            logger.warning(f"parameter file '{path}', line {number}: {message}")

    try:
        # A comment may be in any encoding.
        with open(path, encoding="utf-8", errors="replace") as file:
            lines = file.readlines()
    except OSError as error:
        if isinstance(error, FileNotFoundError) and path == _DEFAULT_PATH:
            if log:
                logger.info(f"no parameter file '{path}', using the built-in defaults")
            return {}
        raise ValueError(f"cannot read parameter file '{path}': {error.strerror}") from error

    defaults = default_parameters()
    values = {}
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, equals, rest = line.partition("=")
        name = name.strip()
        if not equals:
            warn(number, f"ignored, expected 'name = value', got {line!r}")
            continue
        if name not in defaults:
            warn(number, f"ignored, unknown solver parameter {name!r}")
            continue
        kind = type(defaults[name])
        value = (rest.split() or [""])[0]
        try:
            value = kind(value)
        except ValueError:
            pass  # still text, which _check_value reports
        try:
            _check_value(name, value, kind)
        except ValueError as error:
            raise ValueError(f"parameter file '{path}', line {number}: {error}") from None
        if name != "time_limit":
            values[name] = value
        elif value != 0:
            warn(number, "time_limit is ignored, set the time limit with -t")
    return values


def load_parameters(
    params: str | Mapping[str, int | float], *, log: bool = True
) -> dict[str, int | float]:
    """All solver parameters except ``time_limit``: the built-in defaults and the given values.

    A parameter file has one ``name = value`` per line; ``#`` starts a comment. An unknown name in
    it is ignored with a warning. If there is no file at the default path ``"params"``, the
    built-in defaults are used.

    Args:
        params: Path of a parameter file, or parameter values by name.
        log: Whether to log the warnings about the file.

    Returns:
        The parameter values by name.

    Raises:
        ValueError: If the file cannot be read, or a value does not fit; for a mapping also if a
            name is unknown or is ``time_limit``.
    """
    if isinstance(params, Mapping):
        check_parameters(params)
        given = params
    else:
        given = _read_file(params, log)
    values = {**default_parameters(), **given}
    del values["time_limit"]
    return values
