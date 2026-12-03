# Common Accelerator Architecture Model

This is the shared vocabulary used across the study. It is a reasoning framework, not a claim that all vendors implement the same structures.

## 1. Start from a workload

A workload is more than an operation count. Describe operation type, tensor shapes, precision, sparsity, access pattern, reuse, working-set size, parallelism, and performance target.

Examples:
- GEMM: regular matrix reuse and high arithmetic intensity.
- Attention: matrix operations plus reductions, softmax, and KV-cache traffic.
- MoE: routing, irregular movement, expert GEMMs, and communication.
- Embedding: indirect memory access and irregular aggregation.

## 2. Four architectural planes

### Compute plane
- Scalar/vector/matrix engines.
- Execution lanes, warps/waves, systolic arrays.
- Scheduling, issue, dependency tracking, and accumulators.

### Storage plane
- Registers and local SRAM.
- Caches and shared/local scratchpads.
- Memory controllers and external memory.
- Capacity, latency, bandwidth, locality, and conflicts.

### Movement plane
- Load/store pipelines, DMA/copy engines, descriptors.
- Barriers, fences, queues, producer/consumer coordination.
- On-chip fabric and die-to-die paths.

### Control and software plane
- ISA and programming model.
- Compiler, code generator, runtime, driver.
- Work submission, memory mapping, synchronization, observability.

The four planes interact. They are not necessarily four physically separate blocks.

## 3. The system hierarchy

```text
transistor / circuit
    ↓
execution or memory unit
    ↓
compute cluster / slice / partition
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

The exact names and boundaries differ by vendor. Always state the product generation and level being discussed.

## 4. Performance is constrained by multiple resources

A first-order bound for a compute workload is:

```text
attainable performance <= min(
    compute throughput,
    data-delivery limit,
    communication limit,
    dependency / synchronization limit
)
```

This is a reasoning aid, not a universal timing equation. Real execution may overlap resources, and the bottleneck can move as the workload or mapping changes.

Ask whether compute is occupied, enough independent work exists to hide latency, data is reused at the right level, requests are balanced across partitions, copy/compute stages overlap, synchronization exposes latency, topology matches parallel decomposition, and compiler output matches the intended operations.

## 5. Co-design loop

```text
workload characterization
       ↓
architectural requirements
       ↓
hardware resources and interfaces
       ↓
programming model / ISA
       ↓
compiler and runtime mapping
       ↓
measured or modeled behavior
       ↓
revise workload mapping, compiler, or architecture
```

The loop is the central theme of this repository. It prevents the study from becoming a disconnected list of hardware blocks or software APIs.
