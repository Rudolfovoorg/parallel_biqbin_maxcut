"""The file of a run: a TOML file with options, or a text file with only solver parameters.

A TOML file has a ``[pipeline]`` table and one table per stage. The keys of a table are the long
option names without ``--``. Only the keys of ``[solver.parameters]`` are not options: they are the
solver parameters, whose names, types and defaults come from ``biqbin_module.default_parameters``.
"""

import argparse
import sys
import tomllib
from argparse import SUPPRESS, Action, ArgumentTypeError, BooleanOptionalAction
from collections.abc import Mapping, Sequence
from typing import Any

from biqbin.biqbin_module import default_parameters
from biqbin.logging import logger

TABLES = ("pipeline", "reader", "problem", "solver", "solution", "writer")
"""Tables that a TOML file may have."""

SELECTORS = ("problem", "format", "solver", "writer")
"""Keys of ``[pipeline]`` that select the components of the run."""

_DEFAULT_PATH = "params"
_MAX_INT = 2**31 - 1  # the solver stores integer parameters in a C int
_ON_OFF = ("adjust_TriIneq", "include_Pent", "include_Hepta", "root", "use_diff")


# ------------------------------------------------------------------------- solver parameters


def load_parameters(
    params: str | Mapping[str, int | float], *, log: bool = True
) -> dict[str, int | float]:
    """All solver parameters except ``time_limit``: the built-in defaults and the given values.

    A text file has one ``name = value`` per line; ``#`` starts a comment. An unknown name in
    it is ignored with a warning. If there is no file at the default path ``"params"``, the
    built-in defaults are used.

    Args:
        params: Path of a text file, or parameter values by name.
        log: Whether to log the warnings about the file.

    Returns:
        The parameter values by name; an on/off parameter is 1 or 0.

    Raises:
        ValueError: If the file cannot be read, or a value does not fit; for a mapping also if a
            name is unknown or is ``time_limit``.
    """
    defaults = default_parameters()
    del defaults["time_limit"]
    if isinstance(params, Mapping):
        given = params
        for name, value in given.items():
            if name == "time_limit":
                raise ValueError(
                    "time_limit is not accepted here; use [solver] time in a config file, "
                    "-t on the command line or the solver's time_limit argument"
                )
            if name not in defaults:
                raise ValueError(f"unknown solver parameter {name!r}; valid: {', '.join(defaults)}")
            _check_value(name, value, type(defaults[name]))
    else:
        given = _read_text_file(params, log)
    values = {**defaults, **given}
    return {name: int(v) if isinstance(v, bool) else v for name, v in values.items()}


def _check_value(name: str, value: object, kind: type) -> None:
    """Raise ``ValueError`` if the value does not fit; ``kind`` is ``int`` or ``float``."""
    is_number = isinstance(value, (int, kind)) and not isinstance(value, bool)
    if name in _ON_OFF:
        valid = isinstance(value, int) and value in (0, 1)  # a bool is an int
        expected = "1 or 0 (or true or false in TOML or Python)"
    elif name == "branchingStrategy":
        valid = is_number and value in (0, 1)
        expected = "0 or 1"
    elif kind is int:
        valid = is_number and 0 <= value <= _MAX_INT
        expected = f"an integer from 0 to {_MAX_INT}"
    else:
        valid = is_number and 0 <= value <= sys.float_info.max
        expected = "a finite number, 0 or more"
    if not valid:
        raise ValueError(f"{name} must be {expected}, got {value!r}")


def _read_text_file(path: str, log: bool) -> dict[str, int | float]:
    """The values that a text file gives, without ``time_limit``."""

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
    if log:
        logger.info(f"using the parameter file '{path}'")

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


# --------------------------------------------------------------------------------- TOML file


def load_config(
    path: str,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, int | float]]:
    """Read a TOML file and check everything except the options, which ``config_values`` checks.

    Args:
        path: Path of the TOML file.

    Returns:
        The ``SELECTORS`` that the file has, its options by table, and the values of all solver
        parameters. Every ``_`` in the name of an option is replaced with ``-``.

    Raises:
        ValueError: If the file cannot be read, is not valid TOML, has an unknown table or a
            key outside a table, or has the same key in both spellings; also if a selector is
            not a string or a solver parameter is not valid.
    """
    try:
        with open(path, "rb") as file:
            content = tomllib.load(file)
    except OSError as error:
        raise ValueError(str(error)) from error

    options = {}
    for name, table in content.items():
        if not isinstance(table, dict):
            raise ValueError(f"key '{name}' must be inside a table")
        if name not in TABLES:
            raise ValueError(f"unknown table [{name}]; valid: {', '.join(TABLES)}")
        options[name] = {}
        for key, value in table.items():
            key = key.replace("_", "-")
            if key in options[name]:
                raise ValueError(f"[{name}] {key} is given twice, with '-' and with '_'")
            options[name][key] = value

    pipeline = options.get("pipeline", {})
    selectors = {key: pipeline.pop(key) for key in SELECTORS if key in pipeline}
    for key, value in selectors.items():
        if not isinstance(value, str):
            raise ValueError(f"[pipeline] {key} must be a string, got {value!r}")

    solver = options.get("solver", {})
    # A custom solver may have its own --parameters option; the value of that is not a table.
    table = solver.pop("parameters") if isinstance(solver.get("parameters"), dict) else {}
    try:
        parameters = load_parameters(table)
    except ValueError as error:
        raise ValueError(f"[solver.parameters]: {error}") from error
    if "TriIneq" in table and parameters["adjust_TriIneq"]:
        raise ValueError(
            "[solver.parameters]: TriIneq has no effect while adjust_TriIneq is 1; "
            "set adjust_TriIneq = 0"
        )
    return selectors, options, parameters


def _keys(action: Action) -> list[str]:
    """The config keys of an option; none if it cannot be set in a config file."""
    if action.help == SUPPRESS or action.dest == "config":
        return []
    names = [s[2:].replace("_", "-") for s in action.option_strings if s.startswith("--")]
    if isinstance(action, BooleanOptionalAction):
        return [name for name in names if not (name[:3] == "no-" and name[3:] in names)]
    return names


def _convert(action: Action, value: Any, label: str) -> Any:
    """The value that ``action`` stores for a config value; ``SUPPRESS`` leaves its default."""

    def must_be(expected: str) -> ValueError:
        return ValueError(f"{label} must be {expected}, got {value!r}")

    # argparse has no public names for the actions that collect several values.
    is_list = isinstance(action, (argparse._AppendAction, argparse._AppendConstAction))
    if is_list or action.nargs not in (None, 0, "?"):
        raise ValueError(f"{label} cannot be set in a config file")

    is_bool = isinstance(value, bool)
    is_on_off = isinstance(action, BooleanOptionalAction)
    is_flag = action.nargs == 0 and (is_on_off or action.const is not None)
    is_counter = action.nargs == 0 and not is_flag

    if is_flag:
        if not is_bool:
            raise must_be("true or false")
        if is_on_off or action.const is True:
            return value
        return action.const if value else SUPPRESS
    if is_counter:
        if is_bool or not isinstance(value, int) or value < 0:
            raise must_be("an integer, 0 or more")
        return value
    if action.nargs == "?" and value is True:  # the option without its value, such as --log-dir
        if not isinstance(action.const, str):
            return action.const
        value = action.const  # argparse converts a string const like a given value
    elif is_bool or not isinstance(value, (str, int, float)):
        raise must_be("a string or a number")

    result = str(value)
    if action.type is not None:
        try:
            result = action.type(result)
        except ArgumentTypeError as error:
            raise ValueError(f"{label}: {error}") from error
        except (ValueError, TypeError) as error:
            raise ValueError(f"{label}: invalid value {value!r}") from error
    if action.choices is not None and result not in action.choices:
        raise ValueError(f"{label}: {value!r} is not one of {tuple(action.choices)}")
    return result


def config_values(
    config: Mapping[str, Mapping[str, Any]], sections: Mapping[str, Sequence[Action]]
) -> dict[str, Any]:
    """Match the keys of a TOML file with the options of a command line and convert the values.

    A value is converted as on the command line: it goes through the option's ``type`` and
    ``choices``. A flag takes ``true`` or ``false``.

    Args:
        config: Options by table, from ``load_config``.
        sections: The argparse actions of each table, by table name.

    Returns:
        The converted values by ``dest``.

    Raises:
        ValueError: If a key is unknown or belongs in another table, or its value does not fit
            the option.
    """
    options = {
        section: {key: action for action in actions for key in _keys(action)}
        for section, actions in sections.items()
    }
    values = {}
    for section, table in config.items():
        for key, value in table.items():
            if key not in options[section]:
                for other, keys in options.items():
                    if key in keys:
                        raise ValueError(f"key '{key}' belongs in [{other}], not [{section}]")
                valid = ", ".join(sorted(options[section])) or "none"
                raise ValueError(f"unknown key '{key}' in [{section}]; valid: {valid}")
            action = options[section][key]
            result = _convert(action, value, f"[{section}] {key}")
            if result is not SUPPRESS:
                values[action.dest] = result
    return values
