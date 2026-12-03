# 01. Compute Architecture — Technical Argument Map

> This is the compact English source of the chapter's reasoning structure. The Chinese chapter is the reader-facing explanation.

## Central question

How does an accelerator convert parallel work into sustained useful compute throughput?

## Thesis

Peak arithmetic throughput is only one part of compute architecture. Real throughput depends on the match between workload shape, execution organization, scheduling, operand delivery, and the compiler's mapping decisions.

## Argument chain

1. **Workloads are heterogeneous.** GEMM/FFN, Attention, MoE, and Embedding contain different mixes of matrix, vector, scalar, reduction, control, memory, and communication work.
2. **Compute specialization is a design choice.** Scalar, vector, and matrix are useful categories of work, not necessarily separate physical units on every chip.
3. **Parallel execution models are not synonyms.** SIMD exposes vector lanes; SIMT exposes threads grouped for execution; AMD Wavefront is a generation-defined work-item group; a systolic array is a spatial dataflow organization.
4. **Vendor implementations differ.** NVIDIA organizes programmable GPU execution around SMs and warps; CDNA4 defines 64-work-item wavefronts with SALU/VALU and EXEC mask semantics; TPU TensorCore is a subsystem containing MXU(s), VPU, and Scalar Unit.
5. **Latency hiding requires independent work.** TLP can switch among ready warps/wavefronts; ILP exposes independent instructions within an execution stream. Occupancy measures residency capacity, not achieved utilization.
6. **Matrix engines create an operand-supply problem.** Their throughput depends on tile mapping, operand layout, register/local-memory staging, data movement, accumulation, and compiler code generation.
7. **Architecture is trade-off.** Specialization improves throughput/energy for target operations but reduces flexibility and increases constraints on mapping and data supply.

## Comparison boundaries

- NVIDIA Warp is a CUDA execution/programming group, not a direct physical equivalent of an AMD Wavefront or TPU MXU.
- AMD's 64-work-item statement in this chapter is explicitly scoped to CDNA4 ISA documentation. Do not generalize it to every AMD generation.
- Google's TPU TensorCore is a larger compute subsystem than NVIDIA's Tensor Core. MXU array dimensions and counts vary by TPU generation.
- Public programming models do not fully disclose physical microarchitecture. Do not infer an exact scheduler or floorplan from a software abstraction.

## Evidence anchors

- NVIDIA CUDA Programming Guide, Programming Model: https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
- AMD CDNA4 ISA Reference Guide: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf
- Google Cloud TPU Architecture: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm

## Required causal conclusion

Workload shape creates different compute demands → the architecture chooses general-purpose and specialized execution resources → the programming model groups and exposes parallel work → schedulers and compilers keep resources supplied → operand delivery and resource constraints determine achieved throughput.

## What this chapter deliberately excludes

- Exhaustive instruction latency/throughput catalogues.
- Exact per-SKU execution-unit counts unless needed for a specific comparison.
- Reverse-engineering hidden scheduler state machines.
- Treating all vendors' similarly named blocks as equivalent.
- Detailed memory hierarchy and interconnect mechanisms, which are developed in later chapters.
