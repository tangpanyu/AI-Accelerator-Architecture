# Authoring Guide

## Purpose

Write a compact teaching text that explains why an accelerator is designed in a particular way and how software uses that design. Do not turn the repository into a vendor glossary, parameter catalogue, or collection of copied specifications.

## Language workflow

Use a two-layer writing process:

1. **English technical argument map:** define the central question, claims, causal chain, canonical terminology, comparison boundaries, and evidence needed. This is the source of the technical structure, not a second full textbook.
2. **Chinese teaching text:** explain the same argument naturally and completely for the reader. Preserve English technical terms where they are the canonical names. Do not translate sentence-by-sentence.

Before publishing, cross-check the Chinese text against the English argument map. Every important claim, qualifier, causal link, and limitation in the map must remain present in the teaching text.

English briefs should stay short. Their job is to preserve the logic and prevent semantic drift, not to double the reading workload.

## Default structure for a topic

Use only the sections needed to answer the topic's central question:

1. **Design pressure:** what problem or bottleneck motivates this mechanism?
2. **Mental model:** one clear diagram and a short explanation.
3. **Mechanism:** what resources exist, how data/control flows, and what constraints apply?
4. **Vendor comparison:** how NVIDIA, AMD, and Google address the same problem, where comparison is meaningful.
5. **Software consequence:** what the programmer, ISA, compiler, or runtime sees.
6. **Trade-off:** what improves, what becomes more expensive, and what remains unknown.
7. **Recap:** a short causal summary and a few self-check questions.

Do not force every topic to contain every section. Avoid repeating the same vendor introduction in every chapter.

## Three levels of depth

- **Core principle:** include in the main text when it explains a recurring design problem.
- **Representative mechanism:** explain enough detail to understand one or two important implementations.
- **Microarchitectural detail:** place in a reference note or appendix unless it changes the main design conclusion.

Do not pursue exhaustive instruction catalogues, every SKU parameter, or undocumented internal structures merely for completeness.

## Diagrams

Prefer 2–4 explanatory diagrams per chapter, not decorative images.

Useful types:
- Architecture hierarchy: how units and system levels relate.
- Data path: where operands originate, stage, execute, and return.
- Execution timeline: overlap, dependencies, waits, and bubbles.
- Mapping: logical work → software-visible layout → hardware execution resource.

Every diagram should identify its scope and architecture generation, distinguish logical from physical relationships, and mark unknown details as not disclosed. Use 'schematic / not to scale' where appropriate.

## Pseudocode and real code

Pseudocode is the default in explanatory documents. It should expose ordering, dependencies, ownership, and synchronization without pretending to compile.

Real code is optional and belongs in `labs/` only when it verifies a meaningful claim or demonstrates an observable behavior. Not every chapter or topic needs code. Link to mature upstream examples rather than duplicating them.

When a lab is justified, record target hardware/generation, driver/compiler/toolkit versions, build/run steps, relevant IR/ISA or profiler output, and what the result does and does not prove.

## Evidence discipline

Distinguish evidence explicitly:

| Label | Meaning |
|---|---|
| SPEC | Official vendor documentation or architecture specification |
| PAPER | Peer-reviewed paper or technical report |
| SOURCE | Behavior visible in public source code |
| MEASURED | Direct measurement on identified hardware/software |
| MODEL | Simulation or analytical estimate |
| INFERRED | Reasoned interpretation, not directly disclosed |
| NOT DISCLOSED | Public evidence does not establish the detail |

Record architecture generation, date, and scope for numerical claims. Do not mix per-core, per-chip, per-package, per-board, and per-pod values.

## Cross-vendor comparison

For each shared design problem:
1. Explain the common problem without vendor terminology.
2. Describe the real mechanism used by each vendor where evidence exists.
3. State what is comparable and what is not.
4. Explain the design trade-off.
5. Connect the mechanism to the software interface and workload consequence.

Do not manufacture symmetry. If one vendor does not expose an equivalent public mechanism, say so.

## Writing style and size control

- Explain the mechanism before listing terminology.
- Define a term when it first becomes necessary.
- Prefer one clear diagram and one concrete example over several dense tables.
- Use tables for comparisons, not as a substitute for explanation.
- Keep the main text focused; move specialist details to linked references.
- End with: design pressure → mechanism → software consequence → trade-off.
- A chapter is complete when its central question is answered, not when every related fact has been collected.
