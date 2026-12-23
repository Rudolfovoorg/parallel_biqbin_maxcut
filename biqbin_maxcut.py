"""Command-line entry point for Max-Cut problems."""

from biqbin.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(prog="biqbin_maxcut.py", problem="maxcut"))
