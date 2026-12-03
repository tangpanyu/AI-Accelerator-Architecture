# Labs

This directory holds small, focused experiments that support the architecture study.

Study documents use diagrams and pseudocode for explanation. Actual code belongs here when an experiment can verify an architectural or compiler claim.

## Principles

- Do not require a runnable kernel for every chapter.
- Prefer one experiment that answers a meaningful question over many toy examples.
- Keep vendor-specific implementations separate where programming models differ.
- Share input shapes, benchmark methodology, and result formats where possible.
- Record hardware generation, driver, compiler/toolkit, library versions, build flags, and measurement method.
- Save relevant generated IR/ISA/disassembly and profiler output when redistribution is allowed.
- Separate measured hardware results from simulator output and analytical estimates.

## Planned areas

- `common/`: shared benchmark conventions, parsers, plots, and analysis helpers.
- `nvidia/`: CUDA microbenchmarks and kernel experiments.
- `amd/`: HIP/AMDGPU experiments.
- `google/`: Pallas/Mosaic examples; hardware measurements only when TPU access is available.
- `cross-vendor/`: equivalent workload definitions and comparison harnesses.

A lab is useful when it states a hypothesis, makes a controlled change, records evidence, and explains the limits of the conclusion.
