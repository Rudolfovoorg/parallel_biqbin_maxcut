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

    The flag takes no value, warns with a ``UserWarning`` that names ``replacement`` and stores
    ``const`` in ``dest``. It has no default, so it never overwrites the one of the other option.

    Example:
        ``parser.add_argument("--old", action=DeprecatedAlias, dest="new", const=True,
        replacement="--new", help=argparse.SUPPRESS)``
    """

    def __init__(self, option_strings, dest, replacement="", **kwargs):
        kwargs.update(nargs=0, default=argparse.SUPPRESS)
        super().__init__(option_strings, dest, **kwargs)
        self.replacement = replacement

    def __call__(self, parser, namespace, values, option_string=None):
        warnings.warn(
            f"[DEPRECATED] `{option_string}` is deprecated, use `{self.replacement}` instead",
            UserWarning,
        )
        setattr(namespace, self.dest, self.const)


class DeprecatedVerbosity(DeprecatedAlias):
    """A ``DeprecatedAlias`` that sets a minimum verbosity: 1 for INFO, 2 for DEBUG.

    A higher value already stored in ``dest`` is kept. ``biqbin.pipeline.parse_args`` applies the
    destination ``verbose_floor`` to ``-v``.

    Example:
        ``parser.add_argument("-i", "--info", action=DeprecatedVerbosity, dest="verbose_floor",
        const=1, replacement="-v", help=argparse.SUPPRESS)``
    """

    def __call__(self, parser, namespace, values, option_string=None):
        verbosity = max(getattr(namespace, self.dest, 0), self.const)
        super().__call__(parser, namespace, values, "/".join(self.option_strings))
        setattr(namespace, self.dest, verbosity)
