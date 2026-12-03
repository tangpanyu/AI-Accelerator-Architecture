# Study Map

## The question that connects the whole project

How does an AI workload become useful computation on a real accelerator, and why do different hardware designs make different trade-offs?

```text
             AI workload
                  ↓
       What resource is under pressure?
                  ↓
  ┌──────────┬──────────┬───────────┬────────────┐
  │ Compute  │ Storage  │ Movement  │ Interconnect│
  └──────────┴──────────┴───────────┴────────────┘
                  ↓
       Programming model and ISA
                  ↓
        Compiler / Runtime / Driver
                  ↓
       Mapping, execution, evidence
                  ↺
        revise design or mapping
```

## Why six chapters?

1. **Compute** establishes what performs operations and how parallel work is scheduled.
2. **Memory** establishes where data resides and the cost of accessing and reusing it.
3. **Data movement** explains how data is staged and how movement overlaps computation.
4. **Interconnect** explains how resources communicate within and beyond a chip.
5. **Software interface** explains how hardware capabilities are exposed and used.
6. **Co-design** combines the previous ideas to explain real workloads and design choices.

These are teaching boundaries, not physically independent subsystems. For example, a TMA operation touches compute-side issue, memory, data movement, synchronization, compiler lowering, and workload mapping.

## Three recurring workloads

| Workload | What it reveals |
|---|---|
| GEMM / FFN | Matrix throughput, operand delivery, data reuse, tiling, pipeline overlap |
| Attention | Mixed compute, reductions, cache capacity, bandwidth, locality, online algorithms |
| MoE | Irregular movement, routing, expert compute, collectives, topology and scaling |

Use these workloads as recurring examples, not as three additional full courses.

## How to compare vendors

Every topic follows this order:

1. State the common design problem.
2. Explain the architecture principle without vendor-specific names.
3. Compare NVIDIA, AMD, and Google implementations where a real comparison exists.
4. Explain why the designs differ and what each choice costs.
5. Connect the design to programming model/compiler behavior and workload consequences.

Coverage is intentionally asymmetric. NVIDIA, AMD, and Google do not expose identical hardware abstractions, and some implementation details are not public.

## Reading rule

Read the main text for the causal model. Open detailed vendor references only when a question requires them. The goal is not to read every source; it is to build a mental model that lets you ask and answer better questions.
