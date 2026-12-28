# Solutions

Solver `compute()` methods return a solution object on MPI rank 0 and `None`
on worker ranks. Use `solution` for the problem-specific result and
`meta_data` for run statistics. These objects are normally created by the
solver rather than constructed directly by application code.

Saved JSON includes `meta_data["parameters"]["objective_scale"]` alongside `gcd`
when metadata is enabled. `objective_scale` is `1` for an unscaled objective and
`2` when QUBO/QBO coefficients were doubled to obtain integers. `gcd` separately
records the divisor used to optimize the Max-Cut weights.

Reported QUBO and BQP objective values already use the original units and include
the original offset; do not divide them again. Underlying Max-Cut results and
SDP/heuristic diagnostics describe the transformed problem. BQP penalty and
transformation constants likewise remain in internal units.

::: biqbin.SolutionMaxCut
    options:
      members:
        - register_arguments
        - from_args
        - solution
        - problem
        - meta_data
        - format_summary
        - print_computed_solution

::: biqbin.SolutionQubo
    options:
      members:
        - solution
        - problem
        - meta_data
        - format_summary
        - print_computed_solution

::: biqbin.SolutionBQP
    options:
      members:
        - solution
        - problem
        - meta_data
        - format_summary
        - print_computed_solution
