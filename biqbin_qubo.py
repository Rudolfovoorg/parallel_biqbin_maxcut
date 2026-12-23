"""Command-line entry point for quadratic unconstrained binary optimization problems."""

from biqbin.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(prog="biqbin_qubo.py", problem="qubo"))
