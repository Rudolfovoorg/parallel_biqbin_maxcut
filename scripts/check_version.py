"""Require the working-tree solver version to exceed a Git base revision."""

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = "biqbin/biqbin_base.py"


def read_version(source: str) -> tuple[int, ...]:
    """Read a literal MAJOR.MINOR.PATCH assignment without importing the solver."""
    values = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        )
    ]
    if len(values) != 1:
        raise ValueError(f"{VERSION_FILE} must define __version__ exactly once")
    version = ast.literal_eval(values[0])
    if not isinstance(version, str) or not re.fullmatch(
        r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version
    ):
        raise ValueError("__version__ must be a MAJOR.MINOR.PATCH string without leading zeros")
    return tuple(int(part) for part in version.split("."))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_ref", help="Git revision to compare against, such as origin/main")
    args = parser.parse_args(argv)
    try:
        base_source = subprocess.run(
            ["git", "show", f"{args.base_ref}:{VERSION_FILE}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        base = read_version(base_source)
        current = read_version((ROOT / VERSION_FILE).read_text(encoding="utf-8"))
        base_text = ".".join(map(str, base))
        current_text = ".".join(map(str, current))
        if current <= base:
            raise ValueError(
                f"Version must increase: base={base_text}, current={current_text}. "
                f"Update __version__ in {VERSION_FILE}."
            )
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
        detail = (
            (error.stderr or str(error)).strip()
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        print(f"Version check failed: {detail}", file=sys.stderr)
        return 1
    print(f"Version increased: {base_text} -> {current_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
