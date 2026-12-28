"""TOML config file for the command line (standard library only).

A config file has a ``[pipeline]`` table and one table per stage. The keys of a table are the long
option names without ``--``. ``[solver.parameters]`` is not matched with options: ``biqbin.pipeline``
takes it out first.
"""

import argparse
import tomllib
from argparse import SUPPRESS, Action, ArgumentTypeError, BooleanOptionalAction
from collections.abc import Mapping, Sequence
from typing import Any

TABLES = ("pipeline", "reader", "problem", "solver", "solution", "writer")
"""Tables that a config file may have."""


def load_config(path: str) -> dict[str, dict[str, Any]]:
    """Read a config file and check its tables, but not the keys inside them.

    Args:
        path: Path of the TOML file.

    Returns:
        The tables of the file by name. Every ``_`` in a key is replaced with ``-``.

    Raises:
        ValueError: If the file cannot be read, is not valid TOML, has an unknown table or a
            key outside a table, or has the same key in both spellings.
    """
    try:
        with open(path, "rb") as file:
            content = tomllib.load(file)
    except OSError as error:
        raise ValueError(str(error)) from error

    config = {}
    for name, table in content.items():
        if not isinstance(table, dict):
            raise ValueError(f"key '{name}' must be inside a table")
        if name not in TABLES:
            raise ValueError(f"unknown table [{name}]; valid: {', '.join(TABLES)}")
        config[name] = {}
        for key, value in table.items():
            key = key.replace("_", "-")
            if key in config[name]:
                raise ValueError(f"[{name}] {key} is given twice, with '-' and with '_'")
            config[name][key] = value
    return config


def _keys(action: Action) -> list[str]:
    """The config keys of an option; none if it cannot be set in a config file."""
    if action.help == SUPPRESS:
        return []
    names = [s[2:].replace("_", "-") for s in action.option_strings if s.startswith("--")]
    if isinstance(action, BooleanOptionalAction):
        names = [name for name in names if not (name[:3] == "no-" and name[3:] in names)]
    return [name for name in names if name != "config"]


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
    """Match the keys of a config with the options of a command line and convert the values.

    A value is converted as on the command line: it goes through the option's ``type`` and
    ``choices``. A flag takes ``true`` or ``false``.

    Args:
        config: Tables returned by ``load_config``.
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
