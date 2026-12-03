# 01. Compute Architecture

> Central question: how does an accelerator turn parallel work into sustained useful compute throughput?

## 1. Start from the workload

An AI workload contains different kinds of operations. GEMM is dominated by regular matrix multiplication. Attention combines matrix multiplication with reductions, normalization, and data-dependent memory access. MoE adds routing and irregular communication.

A single general-purpose execution pipeline is not equally efficient for every operation. Accelerator design therefore begins by deciding which forms of parallel work deserve dedicated hardware and which should remain programmable.

## 2. Three broad forms of computation

### Scalar execution

Scalar units handle control, address calculations, loop conditions, pointer arithmetic, and other operations that are not naturally expressed as wide data-parallel work.

### Vector execution

Vector/SIMD execution applies an operation across multiple data elements. It is useful for elementwise operations, reductions, conversions, and address/data manipulation.

### Matrix execution

Matrix engines perform structured multiply-accumulate operations at much higher throughput and energy efficiency than building the same work from ordinary scalar/vector instructions.

These are conceptual categories, not three mutually exclusive physical blocks in every chip.

## 3. Different ways to expose parallel work

| Model | Basic idea | Architectural consequence |
|---|---|---|
| SIMD | One instruction operates across multiple lanes | Data elements share an instruction and execution control |
| SIMT | Many threads execute a common instruction stream, with masks for divergence | Programmer sees threads; hardware groups and schedules them |
| Wavefront execution | A group of work-items is issued together on vector resources | Register use and wave scheduling affect latency hiding |
| Systolic array | Data moves through a regular array of processing elements | High matrix throughput depends on feeding the array and matching tile shape |

Do not treat these models as simple synonyms. They describe different programming and execution abstractions.

## 4. NVIDIA, AMD, and Google: compare the execution contract

### NVIDIA

A CUDA thread is the programming abstraction. Threads are grouped into warps, and warps are scheduled on an SM. The SM contains multiple execution pipelines, including scalar/vector arithmetic resources and Tensor Cores. A warp's eligibility depends on dependencies, barriers, and available execution resources.

The important design question is not merely how many CUDA cores or Tensor Cores exist. It is how warps are selected, how operands reach the pipelines, and how latency is hidden by instruction-level and thread-level parallelism.

### AMD

HIP exposes a thread-oriented programming model, while the hardware executes groups of work-items as wavefronts on Compute Units. The CU contains vector/scalar execution resources and matrix instructions such as MFMA or WMMA, depending on architecture generation.

The important design question is how wavefront scheduling, VGPR/SGPR allocation, LDS usage, and matrix instruction operand layouts constrain the amount of useful work in flight.

### Google TPU

TPU's TensorCore is a larger compute subsystem, not a direct synonym for NVIDIA's Tensor Core. Public Pallas/JAX descriptions expose a model involving MXU matrix computation, VPU vector work, Scalar Unit control, and explicit memory spaces such as VMEM/SMEM.

The important design question is how the compiler and programming model organize work for a specialized matrix engine and coordinate it with vector/scalar work and data movement. Details vary by TPU generation.

## 5. The common bottleneck: keeping execution resources busy

Peak compute throughput is useful only if the machine can continuously supply independent work and operands.

```text
work becomes ready
       ↓
dependencies and synchronization are satisfied
       ↓
scheduler selects eligible work
       ↓
operands reach the execution pipeline
       ↓
operation executes and produces a result
       ↓
result becomes available to dependent work
```

A stall is not automatically wasted performance. If other eligible work can issue, the machine may hide the wait. Conversely, high nominal occupancy does not guarantee that the relevant execution pipeline receives enough independent instructions.

Useful questions:
- Is the bottleneck instruction issue, execution throughput, operand delivery, or dependency latency?
- Is there enough independent work within one thread/wave, or must latency be hidden across multiple warps/waves?
- Does register pressure reduce the number of resident work groups?
- Does the matrix engine have enough work and enough operands to stay busy?

## 6. Matrix engines change the shape of the problem

A matrix engine increases arithmetic throughput, but it also increases the rate at which operands must be delivered and results must be accumulated.

This creates a coupled design problem:

- The compute array determines preferred matrix shapes and data types.
- Register files and local SRAM determine how operands and accumulators are staged.
- Data movement engines and pipelines determine whether the array is fed continuously.
- The compiler determines how logical tiles map to the hardware's execution and storage constraints.

Therefore, a matrix engine cannot be understood from its peak FLOPS alone. Its operand path and surrounding memory system are part of the compute architecture.

## 7. Pseudocode: the conceptual execution loop

```text
for each work tile:
    make input operands available
    wait until required dependencies are satisfied
    issue matrix / vector / scalar operations
    track completion of asynchronous operations
    make results available to the next stage
```

This is explanatory pseudocode, not a literal implementation of any vendor's scheduler.

## 8. Cross-vendor comparison

| Question | NVIDIA | AMD | Google TPU |
|---|---|---|---|
| Main execution grouping | Warp | Wavefront | Compiler/programming-model-defined work mapped to TPU engines |
| General compute organization | SM pipelines | CU vector/scalar resources | TensorCore subsystem with MXU/VPU/Scalar |
| Matrix execution | Tensor Core instructions | MFMA/WMMA family | MXU systolic execution |
| Main scheduling concern | Warp eligibility, dependencies, issue | Wave scheduling, dependencies, resource allocation | Compiler-managed mapping and coordination of specialized engines |
| Key coupling | Warp scheduling ↔ registers ↔ operand delivery | Wave scheduling ↔ VGPR/LDS ↔ matrix operands | MXU ↔ VMEM/data movement ↔ compiler layout/pipeline |

The table is a starting map. Exact behavior depends on architecture generation; it is not a claim that the scheduling mechanisms are equivalent.

## 9. Design trade-offs

- More specialized matrix hardware can increase throughput and energy efficiency, but reduces flexibility and raises operand-layout and data-supply requirements.
- More programmable execution resources support diverse operations, but may need more scheduling, register, and instruction overhead for dense matrix workloads.
- More resident warps/waves can hide latency, but register and local-memory capacity limit concurrency.
- Larger matrix tiles can improve reuse, but increase storage demand and may reduce the number of concurrent work groups.

## 10. Scope boundary

This chapter establishes the compute execution model. It does not attempt to catalogue every instruction latency, reconstruct every hidden scheduler state machine, or enumerate all SKU-specific execution-unit counts. Those details belong in focused architecture references when they are needed to explain a particular design choice.

## Further reading

- NVIDIA CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA PTX ISA: https://docs.nvidia.com/cuda/parallel-thread-execution/
- AMD LLVM AMDGPU Usage: https://llvm.org/docs/AMDGPUUsage.html
- AMD ROCm documentation: https://rocm.docs.amd.com/
- JAX Scaling Book — TPUs: https://jax-ml.github.io/scaling-book/tpus/
- Google TPU v4 paper: https://arxiv.org/abs/2304.01433

## Self-check

1. Why is a matrix engine not sufficient to guarantee high GEMM throughput?
2. What is the difference between a programming abstraction such as a CUDA thread and a hardware scheduling group such as a warp?
3. Why can high occupancy coexist with poor execution-pipeline utilization?
4. Why should TPU TensorCore not be equated with an NVIDIA Tensor Core?
5. Which parts of the matrix-engine performance problem belong to compute, memory, data movement, and compiler mapping?
