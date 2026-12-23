"""Shared command-line argument helpers (standard library only)."""

import argparse
import warnings
from argparse import ArgumentTypeError


def parse_time_limit(s: str) -> int:
    """
    Parse Slurm-style time limits:
    - "MM" (minutes only)
    - "MM:SS" (minutes and seconds)
    - "HH:MM:SS"
    - "D-HH:MM:SS"
    Returns:
        int: total seconds
    """
    value = s.strip()
    has_days = "-" in value
    days = 0
    if has_days:
        days_text, value = value.split("-", 1)
        if not days_text.isascii() or not days_text.isdecimal():
            raise ArgumentTypeError(f"Invalid time format: {s}")
        days = int(days_text)

    parts = value.split(":")
    if not 1 <= len(parts) <= 3 or any(
        not part.isascii() or not part.isdecimal() for part in parts
    ):
        raise ArgumentTypeError(f"Invalid time format: {s}")

    fields = list(map(int, parts))
    if len(fields) == 3:
        hours, minutes, seconds = fields
    elif len(fields) == 2:
        if has_days:
            hours, minutes = fields
            seconds = 0
        else:
            hours = 0
            minutes, seconds = fields
    elif has_days:
        hours, minutes, seconds = fields[0], 0, 0
    else:
        hours, minutes, seconds = 0, fields[0], 0

    return days * 86400 + hours * 3600 + minutes * 60 + seconds


class DeprecatedAlias(argparse.Action):
    """Argument action for a deprecated flag that maps onto another option's destination.

    The flag takes no value, warns with a ``UserWarning`` and stores ``const`` in ``dest``.
    Its default is ``argparse.SUPPRESS`` so it never overwrites the replacement option's default.

    Example:
        ``parser.add_argument("--old", action=DeprecatedAlias, dest="new", const=True,
        replacement="--new", help=argparse.SUPPRESS)``
    """

    def __init__(self, option_strings, dest, const=None, replacement="", help=None, **kwargs):
        """Create the alias action with fixed ``nargs=0`` and ``default=SUPPRESS``.

        Args:
            option_strings: Option strings of the deprecated flag.
            dest: Destination attribute of the replacement option.
            const: Value stored in ``dest`` when the flag is given.
            replacement: Option string to mention in the warning.
            help: Help text (use ``argparse.SUPPRESS`` to hide the flag).
            **kwargs: Ignored ``nargs`` and ``default``; both are fixed.
        """
        kwargs.pop("nargs", None)
        kwargs.pop("default", None)
        super().__init__(
            option_strings,
            dest,
            nargs=0,
            const=const,
            default=argparse.SUPPRESS,
            help=help,
            **kwargs,
        )
        self.replacement = replacement

    def __call__(self, parser, namespace, values, option_string=None):
        warnings.warn(
            f"[DEPRECATED] `{option_string}` is deprecated, use `{self.replacement}` instead",
            UserWarning,
        )
        setattr(namespace, self.dest, self.const)


class DeprecatedVerbosity(argparse.Action):
    """Argument action for a deprecated flag that sets a minimum verbosity.

    The flag takes no value, warns with a ``UserWarning`` and raises ``dest`` to ``const``; a
    higher value already stored there is kept. ``biqbin.pipeline.parse_args`` applies the
    destination ``verbose_floor`` to ``-v``.

    Example:
        ``parser.add_argument("-i", "--info", action=DeprecatedVerbosity, dest="verbose_floor",
        const=1, replacement="-v", help=argparse.SUPPRESS)``
    """

    def __init__(self, option_strings, dest, const=None, replacement="", help=None, **kwargs):
        """Create the verbosity action with fixed ``nargs=0`` and ``default=SUPPRESS``.

        Args:
            option_strings: Option strings of the deprecated flag.
            dest: Destination attribute of the minimum verbosity.
            const: Minimum verbosity: 1 for INFO, 2 for DEBUG.
            replacement: Option string to mention in the warning.
            help: Help text (use ``argparse.SUPPRESS`` to hide the flag).
            **kwargs: Ignored ``nargs`` and ``default``; both are fixed.
        """
        kwargs.pop("nargs", None)
        kwargs.pop("default", None)
        super().__init__(
            option_strings,
            dest,
            nargs=0,
            const=const,
            default=argparse.SUPPRESS,
            help=help,
            **kwargs,
        )
        self.replacement = replacement

    def __call__(self, parser, namespace, values, option_string=None):
        warnings.warn(
            f"[DEPRECATED] `{'/'.join(self.option_strings)}` is deprecated, "
            f"use `{self.replacement}` instead",
            UserWarning,
        )
        setattr(namespace, self.dest, max(getattr(namespace, self.dest, 0), self.const))
