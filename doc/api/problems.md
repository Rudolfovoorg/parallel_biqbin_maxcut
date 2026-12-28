# Problems

Construct a problem object from your matrices and vectors, then pass it to the
matching [solver](solvers.md). Constructor signatures and descriptions below
come from the Python source.

QUBO objectives are symmetrized and doubled internally only when needed to obtain
integer coefficients; reported values stay in the original units. The same rule
applies to constrained QBOs constructed with `ProblemBQP.from_qubo(Q, A, b, ...)`.
See [input coefficient requirements](../PROBLEM_INSTANCE_FORMATS.md) for examples.

::: biqbin.ProblemMaxCut
    options:
      members:
        - register_arguments
        - from_args
        - maxcut_adjacency_matrix

::: biqbin.ProblemQubo
    options:
      members:
        - Q
        - offset
        - is_minimization
        - maxcut_adjacency_matrix

::: biqbin.ProblemBQP
    options:
      members:
        - from_qubo
        - F
        - c
        - A
        - b
        - offset
        - maxcut_adjacency_matrix
