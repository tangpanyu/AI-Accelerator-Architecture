# Common Accelerator Architecture Model

This model is the shared vocabulary for the study. It describes recurring design pressures, not a claim that all vendors implement the same structures.

## 1. Begin with the workload

Describe a workload by operation mix, tensor shapes, precision, sparsity, access patterns, working-set size, data reuse, parallelism, and target metric.

Three anchor workloads recur throughout the study:
- **GEMM/FFN:** regular matrix reuse and high compute demand.
- **Attention:** matrix work mixed with reductions, elementwise operations, and KV-cache traffic.
- **MoE:** routing, irregular movement, expert GEMMs, and communication.

## 2. Four interacting architectural concerns

### Compute
How much work can execute, in what form, and with what scheduling model?
- Scalar, vector, and matrix engines.
- Lanes, warps/waves, systolic arrays, schedulers, and accumulators.
- Issue throughput, dependencies, ILP/TLP, and latency hiding.

### Storage
Where does working data reside, and what are the capacity, latency, bandwidth, and locality costs?
- Registers, local SRAM, caches, memory controllers, and external memory.
- Software-managed scratchpad vs hardware-managed cache.
- Address mapping, banking, partitioning, and reuse.

### Movement and communication
How does data move between storage levels, compute units, dies, and devices?
- Load/store pipelines, DMA/copy engines, descriptors, and queues.
- Barriers, fences, completion, and producer/consumer coordination.
- On-chip fabric, die-to-die links, and scale-up/scale-out networks.

### Software control
How does software express and schedule work on these resources?
- Programming model and ISA.
- Compiler mapping, code generation, and scheduling.
- Runtime, driver, dispatch, memory management, and synchronization.

These concerns overlap. A hardware block can serve more than one concern, and a software abstraction does not necessarily correspond to one physical block.

## 3. System hierarchy

```text
execution / memory unit
        ↓
compute cluster / cache slice / partition
        ↓
die or chiplet
        ↓
package / accelerator
        ↓
board / host / node
        ↓
scale-up domain
        ↓
cluster / pod / scale-out system
```

Names and boundaries differ by vendor. Always state the architecture generation and the level being discussed.

## 4. The recurring design trade-off

Accelerator design is not simply maximizing FLOPS. It balances compute throughput, effective memory capacity and bandwidth, data movement and communication cost, latency and utilization, power, area, cost, programmability, and implementation complexity.

A useful first-order mental model is:

```text
Useful system performance is constrained by the slowest
or most heavily contended resource that the workload cannot hide:

compute | storage | movement | synchronization | communication
```

This is a reasoning aid, not a universal timing equation. Resources can overlap, and bottlenecks move as workload shape and mapping change.

## 5. The co-design loop

```text
characterize workload
        ↓
identify resource pressure
        ↓
choose hardware organization and interfaces
        ↓
define programming model / ISA
        ↓
map with compiler and runtime
        ↓
evaluate execution and performance
        ↓
revise hardware assumptions or software mapping
```

This loop is the central theme: architecture, compiler, runtime, and workload mapping are mutually constraining decisions.
