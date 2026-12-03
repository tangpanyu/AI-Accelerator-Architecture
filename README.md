# AI Accelerator Architecture & Hardware–Software Co-design

> A comparative study of how AI workloads map onto accelerator hardware across NVIDIA GPUs, AMD Instinct, and Google TPUs.

This repository is a **study framework and technical field guide**, not a new GPU simulator, compiler, kernel library, or RTL implementation.

Its central question is:

> Given an AI workload and a set of system constraints, why is an accelerator designed this way, how does software express and map work onto it, and where does the observed performance come from?

The goal is to connect architecture, execution, memory, data movement, interconnect, ISA, compiler, runtime, and workload behavior in one coherent model.

## Why compare these vendors together?

- **NVIDIA** is a strong reference for programmable GPU execution, high-performance matrix kernels, asynchronous execution, and mature profiling.
- **AMD** is a strong reference for studying an open compiler/runtime stack and tracing software toward ISA and hardware interfaces.
- **Google TPU** is a strong reference for domain-specific accelerator design, explicit memory/dataflow models, and compiler–hardware co-design at system scale.

They are not three equivalent implementations of the same machine. Comparisons must preserve real differences and explicitly mark details that are not publicly disclosed.

## The common thread

We study one connected system:

```text
AI workload
   ↓
Compute, memory, data-movement and communication requirements
   ↓
Hardware architecture and system organization
   ↓
Programming model and ISA
   ↓
Compiler, runtime and driver
   ↓
Execution behavior and measured performance
   ↖___________________________________________|
                 feedback / co-design
```

The recurring design objectives are not only peak FLOPS. They include latency, throughput, goodput, utilization, capacity, bandwidth, energy, area, cost, programmability, and scale-out efficiency.

## Contents

The material is organized by **architectural problem**, not by vendor.

| Chapter | Main question |
|---|---|
| 01. System and design objectives | What is an accelerator system, and what is it optimizing? |
| 02. Compute architecture and execution | How are compute resources organized, scheduled, and fed with instructions? |
| 03. Memory hierarchy and locality | Where does data live, how is it accessed, and how is it reused? |
| 04. Data movement and asynchronous execution | How does data reach compute units without creating bubbles? |
| 05. On-chip fabric and multi-chip systems | How do compute, memory, dies, and devices communicate? |
| 06. ISA and programming model | What capabilities does hardware expose to software? |
| 07. Compiler, runtime, and driver | How does software map work onto the machine and launch it? |
| 08. Workloads and hardware–software co-design | Why do different workloads favor different architectural choices? |

See [the roadmap](docs/roadmap.md) for chapter boundaries and cross-vendor comparison points.

## How each topic is studied

Each topic follows the same reasoning sequence:

1. **Workload pressure** — what problem or bottleneck motivates the design?
2. **Hardware mechanism** — what resources, paths, queues, or synchronization mechanisms exist?
3. **Software contract** — what can a programmer or compiler observe and control?
4. **Mapping and execution** — how does work move through the machine?
5. **Evidence** — what do specifications, papers, source code, disassembly, profilers, or measurements show?
6. **Trade-offs** — what does the design improve, and what does it cost?

A chapter starts with shared principles, then compares NVIDIA, AMD, and Google where evidence exists. It does not force a one-to-one mapping when the architectures differ.

## Documents and code have different jobs

- **Study documents** explain mechanisms, use architecture/dataflow/timing diagrams, and use pseudocode where it clarifies behavior.
- **Labs** contain real source code, build/run instructions, measurements, disassembly, and analysis scripts.
- Not every chapter needs a runnable experiment. Code is added when it can verify a meaningful claim or demonstrate an observable behavior.
- We reuse mature upstream tools instead of reimplementing them.

See [the documentation method](docs/authoring-guide.md), [reference projects](docs/reference-projects.md), and [labs](labs/README.md).

## Scope and non-goals

In scope:
- Publicly documented accelerator architecture and microarchitecture.
- ISA and programming models.
- Compiler lowering/code generation, runtime, and driver boundaries.
- Memory systems, data movement, interconnect, and workload mapping.
- Performance reasoning and evidence-based comparison.

Not the primary goal:
- Recreating proprietary RTL or physical design.
- Building a replacement for CUDA, ROCm, XLA, CUTLASS, or a cycle-accurate simulator.
- Collecting specifications without explaining their architectural consequences.
- Treating unpublished implementation details as facts.

## Evidence discipline

Claims should be distinguished by evidence:

- **SPEC** — vendor specification or official architecture documentation.
- **PAPER** — peer-reviewed paper or technical report.
- **SOURCE** — behavior visible in public source code.
- **MEASURED** — directly measured on identified hardware/software.
- **MODEL** — simulated or analytically estimated result.
- **INFERRED** — reasoned interpretation, not directly disclosed.
- **NOT DISCLOSED** — public sources do not establish the detail.

A simulated result is not a silicon measurement. A logical diagram is not a floorplan. An ISA instruction does not reveal every internal pipeline detail.

## Status

This is the initial project structure. The first work item is to consolidate the existing Google TPU and NVIDIA notes into this common architecture-first outline, then add AMD coverage without creating three disconnected vendor encyclopedias.
