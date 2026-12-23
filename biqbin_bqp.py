"""Command-line entry point for equality-constrained binary quadratic problems."""

from biqbin.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(prog="biqbin_bqp.py", problem="bqp"))
