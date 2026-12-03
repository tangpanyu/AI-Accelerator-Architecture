# Authoring and Evidence Guide

## Purpose

Documents should teach hardware mechanisms and software consequences. They should not become vendor glossaries or long collections of copied specifications.

## Standard chapter structure

Each chapter answers one central question and uses only the sections needed:

1. **Question and motivation** — what problem are we trying to understand?
2. **Mental model** — one concise overview diagram and a short explanation.
3. **Mechanism** — resources, data paths, execution order, synchronization, and constraints.
4. **Vendor implementations** — NVIDIA, AMD, and Google where public evidence supports comparison.
5. **Software contract** — what ISA/API/compiler/runtime exposes or controls.
6. **Workload consequence** — what changes for GEMM, FFN, Attention, MoE, or another workload?
7. **Trade-offs and limits** — what improves, what becomes more expensive, and what remains unknown?
8. **Recap** — a compact summary and a few self-check questions.

Do not force every chapter to use all eight sections. Avoid repeating the same vendor overview in every chapter.

## Three levels of explanation

- **Physical implementation:** dies, units, SRAM macros, links, controllers, and physical organization — only when public evidence supports it.
- **Architectural / execution model:** resources, pipelines, address spaces, synchronization, and observable behavior.
- **Software abstraction:** ISA, compiler IR, programming API, runtime, and profiler view.

A software-visible abstraction is not automatically a physical structure. A logical mesh is not a wiring diagram. A block shape is not necessarily a native instruction shape.

## Diagrams

Prefer a few diagrams that explain relationships over decorative illustrations.

- System hierarchy: die → package → host → node → slice/pod.
- Compute structure: execution units, schedulers, register files, and issue paths.
- Memory hierarchy: storage spaces, cache levels, controllers, and external memory.
- Dataflow: where operands originate, stage, execute, and return.
- Timing: producer/consumer overlap, pipeline stages, waits, and bubbles.
- Mapping: logical tile → physical layout → native execution operation.

Every diagram should label its scope and architecture generation, distinguish logical from physical relationships, and mark unknown details as not disclosed. Use schematic / not to scale where appropriate.

## Pseudocode and code

Documents may use pseudocode to explain ordering, dependencies, ownership, and synchronization. Pseudocode must not pretend to be compilable code.

```text
for each tile:
    start_async_copy(next_tile, staging_buffer[next])
    wait_until(current_tile_is_ready)
    compute(current_tile)
    signal_buffer_reusable(current)
```

Real code belongs in labs when it can verify a claim or demonstrate observable behavior. Not every topic needs a runnable experiment.

A lab should identify target hardware and generation, driver/compiler/toolkit versions, build and run commands, expected observations, relevant IR/ISA/profiler metrics, and what the result does and does not prove.

## Evidence labels

| Label | Meaning |
|---|---|
| SPEC | Vendor specification or official architecture documentation |
| PAPER | Peer-reviewed paper or technical report |
| SOURCE | Behavior visible in public source code |
| MEASURED | Directly measured on identified hardware/software |
| MODEL | Simulated or analytically estimated result |
| INFERRED | Reasoned interpretation, not directly disclosed |
| NOT DISCLOSED | Public evidence does not establish the detail |

When sources disagree, record date, product generation, and exact scope. Never merge per-core, per-chip, per-package, per-board, and per-pod numbers.

## Cross-vendor comparison

For each shared concept:
1. State the common problem.
2. Explain the underlying principle without vendor terminology.
3. Describe each vendor's actual mechanism.
4. State what is comparable and what is not.
5. Explain why the design choices differ.
6. Connect the difference to compiler/programming model and workload behavior.

Do not create false symmetry. If a vendor does not expose an equivalent public mechanism, say so.

## Writing style

- Explain the mechanism before introducing a large list of terms.
- Define a term when it first becomes necessary.
- Use concrete data paths and small examples.
- Prefer one clear diagram over several dense tables.
- Keep tables for comparison, not as a substitute for explanation.
- End with a causal summary: design pressure → mechanism → software consequence → performance trade-off.
