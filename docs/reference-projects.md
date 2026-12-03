# Reference Projects and What to Learn from Them

Reuse mature tools and borrow their modeling ideas. Do not attempt to recreate them in this repository.

## GPU microarchitecture and performance simulation

### Accel-Sim / GPGPU-Sim
- Repository: https://github.com/accel-sim/accel-sim-framework
- Project site: https://accel-sim.github.io/
- Role: trace-driven, cycle-level GPU performance simulation and correlation against real hardware.
- Accel-Sim 2.0 documents Hopper support for TMA, WGMMA, mbarrier, thread-block clusters, and a partitioned chiplet/uGPU memory subsystem.
- Borrow: separate tracing, frontend, simulation engine, statistics, correlation, and tuning; make simulation-vs-silicon correlation a first-class requirement; model asynchronous execution and memory behavior rather than counting instructions alone.
- Boundary: its NVIDIA-specific model is not a universal description of AMD or TPU.

### GPGPU-Sim
- Project site: https://www.gpgpu-sim.org/
- Role: detailed GPU architecture simulation; the performance-model foundation used by Accel-Sim.
- Borrow: explicit modeling of execution resources, pipelines, memory hierarchy, and timing.
- Boundary: always check the exact architecture generation and feature coverage of the simulator version.

## Accelerator architecture and mapping exploration

### Timeloop / Accelergy
- Documentation: https://timeloop.csail.mit.edu/
- Repository: https://github.com/Accelergy-Project/timeloop
- Role: analytical modeling and mapping exploration for tensor-algebra accelerators, including performance and energy projections.
- Borrow: keep workload, architecture, and mapping descriptions separate; treat data reuse and data movement as explicit costs; explore mappings under resource constraints.
- Boundary: an analytical model is not an exact latency predictor for a commercial GPU without calibration.

### MAESTRO
- Repository: https://github.com/maestro-project/maestro
- Role: analytical cost model for DNN dataflows and tiling.
- Borrow: reason explicitly about temporal and spatial reuse; compare dataflows by communication and reuse, not only operation count.

### SCALE-Sim
- Repository: https://github.com/scalesim-project/SCALE-Sim
- Documentation: https://scale-sim-project.readthedocs.io/
- Role: systolic-array accelerator simulation for GEMM, convolution, and related matrix workloads. It models memory movement, double buffering, traces, and newer extensions for sparsity and multi-core analysis.
- Borrow: separate array utilization from memory stalls; model input, weight, and output movement independently; use systolic timelines to explain fill, drain, and steady state.
- Boundary: useful for understanding systolic arrays, but not a complete simulator of a commercial TPU.

## Memory-system modeling

### Ramulator 2.x
- Repository: https://github.com/CMU-SAFARI/ramulator2
- Role: modular, cycle-level DRAM and memory-controller simulation, with support for multiple memory standards including HBM generations.
- Borrow: keep DRAM timing, controller policy, request scheduling, and address mapping explicit; separate memory-controller behavior from cache and compute behavior.
- Boundary: Ramulator models DRAM/controller behavior; it is not a complete GPU cache, NoC, or compute simulator.

## Compiler and kernel implementation references

These are implementation references, not architecture simulators.

### NVIDIA
- CUTLASS / CuTe: https://github.com/NVIDIA/cutlass
- CUDA samples: https://github.com/NVIDIA/cuda-samples
- PTX ISA: https://docs.nvidia.com/cuda/parallel-thread-execution/
- Learn: tile/layout abstractions, warp and warpgroup cooperation, instruction mapping, asynchronous pipelines, and the gap between PTX and SASS.

### AMD
- ROCm LLVM: https://github.com/ROCm/llvm-project
- ROCr Runtime: https://github.com/ROCm/ROCR-Runtime
- Composable Kernel: https://github.com/ROCm/composable_kernel
- ROCK Kernel Driver: https://github.com/ROCm/ROCK-Kernel-Driver
- Learn: the compiler path from HIP/LLVM IR to AMDGPU ISA, runtime/queue boundaries, and public implementation of the software stack.

### Google
- OpenXLA: https://github.com/openxla/xla
- JAX: https://github.com/jax-ml/jax
- Pallas documentation: https://docs.jax.dev/en/latest/pallas/index.html
- MaxText: https://github.com/google/maxtext
- Learn: graph/compiler boundaries, sharding, explicit block and memory-space abstractions, and compiler-managed execution pipelines.

## How these references fit together

| Research question | Starting reference | What this study adds |
|---|---|---|
| How does a GPU execute instructions over time? | Accel-Sim / GPGPU-Sim | Compare public execution models across vendors |
| How should a tensor workload map to an accelerator? | Timeloop / MAESTRO | Connect mapping choices to real GPU/TPU programming models |
| How does a systolic array consume data? | SCALE-Sim | Relate array behavior to TPU architecture and other matrix engines |
| What limits DRAM service? | Ramulator | Connect DRAM/controller effects to cache, NoC, and kernel behavior |
| How does a real kernel map to hardware? | CUTLASS, Composable Kernel, Pallas | Compare programming and compiler contracts |
| How does code become device instructions? | LLVM AMDGPU, CUDA toolchain docs, OpenXLA | Build a cross-vendor compiler/runtime map |

## Selection principle

Use an upstream project when it already answers a well-defined question. This repository should explain the architectural question, point to the best upstream implementation or source, compare the vendor mechanisms, record evidence boundaries, and add a small local experiment only when it contributes something not already provided upstream.

Do not copy upstream source code into this repository. Link to it, record the version or revision when a specific behavior is discussed, and preserve its license and citation requirements.
