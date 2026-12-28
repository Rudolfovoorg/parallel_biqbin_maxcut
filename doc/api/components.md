# Readers and writers

A reader loads a problem instance, and a writer saves a solution. Subclass `FromFile` or `ToFile`
to support your own file format. See the
[runnable example](../CUSTOM_SOLVER.md#example-a-reader-and-a-writer).

The [input format guide](../PROBLEM_INSTANCE_FORMATS.md) lists the built-in readers.

::: biqbin.FromFile
    options:
      members:
        - problem_class
        - register_arguments
        - from_args
        - read

::: biqbin.ToFile
    options:
      members:
        - cli_write_options
        - register_arguments
        - from_args
        - write_from_args
        - write
        - open_output
