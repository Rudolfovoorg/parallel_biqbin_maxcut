"""General command-line entry point: ``python -m biqbin --problem PROBLEM problem_instance``."""

from biqbin.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(prog="biqbin", command="-m biqbin"))
