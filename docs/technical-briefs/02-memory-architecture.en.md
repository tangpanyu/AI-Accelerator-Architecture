# 02. Memory Architecture — Technical Argument Map

> This is the compact English source of the chapter's reasoning structure. The Chinese chapter is the reader-facing explanation.

## Central question

Where does the compute unit's data reside, and why must accelerator memory be organized across different capacities, bandwidths, latencies, scopes, and management models?

## Thesis

Memory hierarchy is not merely a speed-ordered pyramid. Each level has a different scope, capacity, access granularity, physical placement, and control model. Performance depends on matching a workload's working set and access pattern to those levels.

## Argument chain

1. **Separate the metrics.** Capacity, bandwidth, and latency are distinct. HBM can offer high capacity and bandwidth without behaving like low-latency on-chip SRAM.
2. **Separate storage roles.** Registers hold active per-thread/per-work-item state; scratchpads provide explicitly managed local reuse; caches automatically exploit locality; HBM/GDDR provide large device memory.
3. **Separate logical scope from physical placement.** CUDA local memory is a per-thread address space but is typically backed by device memory. A logical private address space is not necessarily physically on-chip.
4. **Cache and scratchpad are different control models.** Cache placement/replacement is hardware-managed; scratchpad placement and reuse are explicit software/compiler responsibilities.
5. **Vendor structures differ.** NVIDIA exposes registers, shared memory, L1/L2 and device memory, with a unified data-cache resource shared by L1 and shared memory on supported designs. AMD CDNA4 combines VGPR/SGPR, LDS, per-CU L1, per-XCD L2, IOD-side Infinity Cache/controllers, and HBM. TPU Pallas exposes HBM, VMEM, SMEM, and semaphore spaces; this is a programming contract, not a complete disclosure of every physical cache.
6. **Access granularity matters.** Banks enable parallel service; same-bank conflicts may serialize. Cache lines, sectors, coalesced transactions, and DRAM bursts describe different levels and must not be conflated.
7. **Memory-controller behavior matters.** HBM bandwidth depends on parallel channels and request scheduling; latency remains distinct from sustained throughput.
8. **Workloads expose different pressures.** GEMM/FFN benefit from tile reuse; Attention Decode stresses KV-cache capacity and bandwidth; MoE can suffer from irregular access and poor locality.

## Comparison boundaries

- NVIDIA's Unified Data Cache description is architecture-dependent; do not assume L1 and shared memory are physically separate on every GPU.
- AMD CDNA4 values such as 160 KB LDS, 64 banks, 32 KB L1 vector cache, 128-byte L1 cache lines, and 4 MB L2 per XCD are generation-specific examples, not universal AMD properties.
- The 32-byte CUDA global-memory transaction description is not the same thing as an L1/L2 cache-line size.
- TPU Pallas memory spaces describe the programming model and legal data operations. Do not infer that all internal caches or physical SRAM structures are fully disclosed.
- A bank conflict formula for one scratchpad generation must not be applied to another vendor or to L1/L2/DRAM.

## Evidence anchors

- NVIDIA CUDA Programming Guide, GPU Hardware Model: https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#gpu-hardware-model
- NVIDIA CUDA Best Practices, Shared Memory Banks: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks
- AMD CDNA4 Architecture Whitepaper: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf
- AMD CDNA4 ISA Reference Guide: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf
- JAX Pallas TPU Quickstart: https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html
- Google TPU System Architecture: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm

## Required causal conclusion

Workload working-set and access pattern → storage capacity/scope/control model → request granularity and locality → cache/scratchpad/memory-controller behavior → effective data supply to compute.

## What this chapter deliberately excludes

- Detailed DMA, TMA, async-copy, and producer/consumer pipeline mechanisms; these belong in Chapter 03.
- Full DRAM timing and row-buffer scheduling models.
- Exhaustive per-SKU capacity/bandwidth tables.
- Exact undocumented cache-bank and physical address-hash functions.
- Treating every vendor's memory spaces as one-to-one equivalents.
