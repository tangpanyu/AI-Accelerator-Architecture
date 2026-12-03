# 01. Compute Architecture — Technical Argument Map

> Compact English source for the chapter's reasoning structure. The Chinese chapter is the reader-facing teaching text.

## Central question

How does an accelerator organize compute resources, schedule parallel work, and sustain useful execution across heterogeneous workloads?

## Thesis

Compute architecture is not a list of core counts. It is the joint design of execution abstractions, hardware scheduling, general-purpose pipelines, specialized matrix engines, operand organization, and compiler mapping. Peak arithmetic throughput is only meaningful when the workload can keep the relevant execution resources supplied and utilized.

## Argument chain

1. **Workloads are heterogeneous.** Transformer blocks mix matrix operations, vector/elementwise operations, reductions, scalar control, irregular memory access, and communication.
2. **Scalar/vector/matrix are work categories, not universal physical blocks.** Specialization is a design decision that trades flexibility for throughput and efficiency.
3. **SIMD, SIMT, Wavefront, and systolic arrays are not peers.** SIMD describes instruction-to-lane behavior; SIMT is a thread-oriented programming/execution model; Warp/Wavefront are execution groups; a systolic array is a spatial matrix dataflow organization.
4. **NVIDIA H100:** CUDA Threads are grouped into 32-thread Warps; CTAs are assigned to SMs; SM subpartitions contain warp scheduling, register, and execution resources; Tensor Cores execute MMA operations, with Hopper exposing warpgroup-level WGMMA as well.
5. **AMD CDNA4:** Work-items are grouped into 64-item Wavefronts; Workgroups execute on a CU; the CU contains SALU/VALU, four 16-wide SIMD processors, register resources, matrix execution resources, and LDS. MFMA is a wavefront-level matrix instruction with distributed operand/result layouts.
6. **Google TPU:** TensorCore is a compute subsystem containing one or more MXUs, a VPU, and a Scalar Unit. MXU uses a systolic array. Pallas exposes program/tile/memory abstractions while the compiler coordinates asynchronous compute units; this is not a CUDA Warp-scheduling model.
7. **Scheduling hides latency.** NVIDIA selects eligible Warps; AMD selects ready Wavefronts across CU execution pipelines; TPU relies more on compiler-managed scheduling of its specialized units. Similar goals do not imply identical mechanisms.
8. **Matrix engines require a data/compute contract.** Native instruction shape, operand fragment layout, accumulator representation, tile mapping, and data delivery jointly determine achieved throughput.
9. **Peak is not sustained performance.** Occupancy measures resident capacity, not utilization. Eligible work, ILP/TLP, tile shape, pipeline fill/drain, non-matrix work, and operand supply all matter.
10. **Design is a trade-off.** Programmable GPU pipelines, SIMD/wavefront execution with matrix instructions, and compiler-managed systolic arrays make different choices about flexibility, specialization, scheduling complexity, and software responsibility.

## Comparison boundaries

- NVIDIA H100 / Hopper is a representative example, not a description of every NVIDIA generation.
- The 64-work-item Wavefront and four 16-wide SIMD description is scoped to AMD CDNA/CDNA4 Instinct documentation; do not generalize to Radeon wave32 or all AMD architectures.
- Google TPU TensorCore is a subsystem; NVIDIA Tensor Core is an SM-level matrix execution unit. The names are not equivalent.
- TPU MXU array sizes vary by generation: Google documents 256×256 for TPU v6e and TPU7x, and 128×128 for earlier versions.
- A Pallas BlockSpec logical tile is not the same as VMEM/VREG physical layout or MXU native operation shape.
- Public block diagrams do not disclose every physical pipeline, crossbar, or scheduling detail. Mark inferred mechanisms as inferred.

## Evidence anchors

- NVIDIA Hopper Architecture In-Depth: https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- NVIDIA Nsight Compute Profiling Guide: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- AMD CDNA4 ISA: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf
- AMD ROCm Compute Profiler CU: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.1/conceptual/cdna/compute-unit.html
- AMD ROCm Compute Profiler pipelines: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.1/conceptual/cdna/pipeline-descriptions.html
- Google TPU System Architecture: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
- JAX Pallas TPU details: https://docs.jax.dev/en/latest/pallas/tpu/details.html
- JAX Scaling Book: https://jax-ml.github.io/scaling-book/tpus/

## Required causal conclusion

Workload operation mix → choice of general-purpose and specialized compute resources → programming/execution grouping → scheduler or compiler coordination → operand and dependency readiness → achieved throughput and utilization.

## Deliberate exclusions

- Full storage hierarchy and bank/cache design (Chapter 02).
- DMA/TMA, asynchronous copy, barriers, and producer/consumer pipelines (Chapter 03).
- Die-to-die and device interconnect (Chapter 04).
- Full ISA encoding, compiler lowering, register allocation, and runtime internals (Chapter 05).
- Exhaustive per-SKU core counts and instruction-latency catalogues.
