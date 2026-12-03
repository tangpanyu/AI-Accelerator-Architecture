# AI Accelerator Architecture & Hardware–Software Co-design

> A concise, cross-vendor study of how modern AI accelerators turn workloads into efficient computation.

This project studies NVIDIA GPUs, AMD Instinct accelerators, and Google TPUs through one shared question:

> How do compute, memory, data movement, interconnect, and software cooperate to deliver higher system performance under power, area, and cost constraints?

This is a study guide and comparative architecture reference. It is not intended to become a new compiler, simulator, kernel library, or RTL implementation.

## The central design problem

An accelerator is not made fast by peak FLOPS alone. Its design must balance compute throughput, memory capacity and bandwidth, data movement, communication scalability, power, area, cost, and programmability.

Software then has to expose, map, schedule, and coordinate work across these resources.

## One connected reasoning loop

```text
AI workload and its bottlenecks
             ↓
Compute / memory / movement / communication requirements
             ↓
Hardware architecture and system organization
             ↓
Programming model and ISA
             ↓
Compiler / runtime / driver mapping
             ↓
Execution behavior and performance evidence
             ↺
      revise mapping or design
```

## Six chapters

The material is organized by architectural problem, not by vendor.

| Chapter | Core question |
|---|---|
| 01. Compute architecture | How does the machine turn parallel work into sustained compute throughput? |
| 02. Memory architecture | Where does data live, how is it accessed, and how is it reused? |
| 03. Data movement and coordination | How does data reach compute units without exposing avoidable bubbles? |
| 04. Interconnect and scaling | How are compute, memory, dies, and devices connected as the system grows? |
| 05. Software interface and execution stack | How does software express hardware capabilities and turn programs into device work? |
| 06. Workload and hardware–software co-design | Why do different workloads favor different architectural choices? |

See [the study map](docs/00-overview.md), [the roadmap](docs/roadmap.md), and [the common architecture model](docs/architecture-model.md).

## How the three vendors are used

- **NVIDIA** provides a reference for programmable GPU execution, matrix engines, asynchronous data movement, and performance tooling.
- **AMD** provides a valuable view into an openly inspectable compiler/runtime stack and the path from software to ISA.
- **Google TPU** provides a domain-specific accelerator example where compute arrays, explicit memory spaces, data movement, and compiler mapping are designed together.

They are not equivalent machines. Each chapter starts with the common design problem, then compares the real mechanisms that each vendor exposes. Missing or undisclosed mechanisms are stated explicitly rather than forced into a false one-to-one mapping.

## Language and writing method

- The **technical argument is first organized in English**: central question, claims, causal chain, terminology, comparison boundaries, and evidence requirements.
- The **main teaching text is written in Chinese**, with canonical English technical terms retained. It is explanatory writing, not a literal translation.
- Short English technical briefs live in `docs/technical-briefs/`. They preserve the argument structure and make it easier to cross-check technical meaning.
- Official specifications, papers, and source links remain in their original language.

This workflow is intended to preserve technical precision without making the main material unnecessarily difficult to read.

## Documents and code have different jobs

- **Documents** explain design motivation, hardware mechanisms, data paths, diagrams, comparisons, and pseudocode.
- **Pseudocode** is the default for explaining execution order, ownership, dependencies, and synchronization.
- **Real code** is kept in `labs/` only when it materially verifies a claim or demonstrates behavior. Not every chapter needs code.
- **Upstream projects** are references to study and reuse, not systems we need to recreate.

See the [authoring guide](docs/authoring-guide.md), [reference projects](docs/reference-projects.md), and [labs](labs/README.md).

## Scope and non-goals

In scope: public architecture and microarchitecture, memory systems, data movement, interconnect, programming models, ISA, compiler/runtime boundaries, and workload mapping.

Not the goal: reverse-engineering every hidden transistor-level detail, writing RTL for commercial chips, reproducing a complete vendor software stack, or collecting every SKU parameter.

## Evidence discipline

Important claims should be distinguishable as SPEC (official specification), PAPER (research paper), SOURCE (public source), MEASURED (real hardware measurement), MODEL (simulation or analytical estimate), INFERRED (reasoned interpretation), or NOT DISCLOSED (not established by public evidence).

A simulation is not a silicon measurement. A logical diagram is not a floorplan. A programming abstraction is not automatically a physical structure.

## Status

The six-chapter structure is established. Chapter 01 is being written using an English technical argument map and a Chinese teaching text.
