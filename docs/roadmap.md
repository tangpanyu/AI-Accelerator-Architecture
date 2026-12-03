# Six-Chapter Roadmap

The six chapters follow the main design pressures of an AI accelerator. They are not six independent vendor courses. Each chapter starts with a shared problem, explains the underlying mechanism, compares NVIDIA/AMD/Google implementations where appropriate, and ends with the design trade-offs.

## 01. Compute architecture — how to increase useful compute throughput

**Central question:** How does the machine turn parallel work into sustained computation?

Core topics:
- Scalar, vector, and matrix execution resources.
- SIMT, SIMD/wavefront, and systolic-array execution models.
- SM, CU, TensorCore, MXU, and specialized engines.
- Warp/wave organization, scheduling, issue, dispatch, and dependency tracking.
- Register files, accumulators, occupancy, ILP, TLP, and latency hiding.
- Matrix instructions, operand organization, precision, and accumulation.

Vendor comparison:
- NVIDIA: SM, warp schedulers, CUDA cores, Tensor Cores, warp groups.
- AMD: CU, Wavefront, VALU/SALU, MFMA/WMMA and matrix-core organization.
- Google: TPU TensorCore as a compute subsystem, MXU, VPU, Scalar Unit, and specialized units.

Do not turn this chapter into a complete instruction-latency catalogue. Exact instruction timings and obscure pipeline details belong in focused references unless they explain a general design choice.

## 02. Memory architecture — how to increase effective capacity and data access efficiency

**Central question:** Where does data live, how is it accessed, and how is it reused?

Core topics:
- Register files and operand storage.
- SRAM, scratchpad, and hardware-managed cache.
- L1/L2, cache slices, memory partitions, and controllers.
- Shared Memory, LDS, VMEM/SMEM, HBM, GDDR, and host memory.
- Cache line, sector, request, bank, burst, row, and channel.
- Locality, coalescing, bank conflicts, address mapping, and partition balance.
- Capacity vs bandwidth vs latency; working sets and reuse.

Vendor comparison:
- NVIDIA: register/shared/L1/L2/HBM organization.
- AMD: VGPR/SGPR/LDS/cache/HBM organization.
- Google: VREG/SREG, VMEM/SMEM, and HBM memory-space model.

Keep architectural storage spaces distinct from unpublished physical bank mappings. Explain why a memory hierarchy exists before listing capacities.

## 03. Data movement and coordination — how to keep compute supplied

**Central question:** How does data reach compute units while useful work continues?

Core topics:
- Load/store paths, copy engines, and DMA.
- Descriptor-based tensor movement, including TMA.
- Global-to-shared/LDS movement and TPU HBM-to-VMEM staging.
- Asynchronous execution and completion semantics.
- Barriers, fences, memory visibility, and producer/consumer ownership.
- Double buffering, multi-stage pipelines, and overlap.
- Multicast and distributed shared-memory movement where supported.

Vendor comparison:
- NVIDIA: TMA, cp.async, mbarrier, cluster-level movement.
- AMD: global-to-LDS paths and generation-specific asynchronous mechanisms.
- Google: DMA, VMEM staging, and Pallas/Mosaic pipeline abstractions.

Compare responsibilities and semantics, not just similarly named APIs. A DMA engine, a load instruction, and a compiler-managed pipeline are different levels of abstraction.

## 04. Interconnect and scaling — how to connect more resources

**Central question:** How are compute units, memory partitions, dies, and devices connected as the system grows?

Core topics:
- Crossbar, NoC, on-chip fabric, routing, and contention.
- Compute-to-cache and compute-to-memory paths.
- Die-to-die links, chiplets, package organization, and HBM attachment.
- PCIe/CXL, NVLink/NVSwitch, Infinity Fabric, ICI, OCS, and DCN.
- Topology, hop count, bisection bandwidth, and locality.
- All-reduce, all-gather, all-to-all, and topology-aware collectives.
- Scale-up vs scale-out boundaries.

Vendor comparison:
- NVIDIA: GPU-local fabric, NVLink, NVSwitch, and scale-out boundary.
- AMD: XCD/IOD, Infinity Fabric, and system-level links.
- Google: D2D, ICI, torus/OCS/Boardfly, and DCN.

Distinguish logical device meshes from physical networks, and link bandwidth from achieved collective bandwidth.

## 05. Software interface and execution stack — how software uses the hardware

**Central question:** How does software express hardware capabilities and turn programs into executable device work?

Core topics:
- Programming model, API, ISA, and virtual ISA.
- PTX vs SASS; AMDGPU ISA; public TPU programming abstractions.
- Layout, tiling, vectorization, fusion, and memory planning.
- IR lowering, instruction selection, register allocation, scheduling, and code generation.
- Executable loading, runtime queues, dispatch, synchronization, and memory management.
- Driver responsibilities and observability through profilers/debuggers.

Vendor comparison:
- NVIDIA: CUDA, PTX/SASS, compiler toolchain, Runtime/Driver.
- AMD: HIP, Clang/LLVM AMDGPU, ROCr/HSA/KFD.
- Google: JAX, StableHLO/HLO, XLA/Shardy, Pallas/Mosaic, PJRT and TPU runtime boundaries.

Go deep only where source code or public interfaces make the boundary inspectable. Do not imply that proprietary compiler backends or TPU machine-level interfaces are fully public.

## 06. Workload and hardware–software co-design — how the pieces interact

**Central question:** Given a real workload, which architectural and software choices determine system performance?

Use three anchor workloads:

### GEMM / FFN
- Compute throughput and matrix-engine utilization.
- Operand delivery, tiling, data reuse, and pipeline overlap.
- Precision, accumulation, and fusion.

### Attention
- Matrix compute mixed with reductions and elementwise operations.
- KV-cache capacity, bandwidth, locality, and data movement.
- Why arithmetic peak alone does not predict decode performance.

### MoE
- Routing and irregular data movement.
- Expert GEMM and communication volume.
- All-to-all, topology, synchronization, and multi-device scaling.

Across all three, use a compact performance model to reason about compute, memory, movement, synchronization, communication, launch/tail overhead, power, and cost. Explain when a bottleneck moves from one resource to another.

## Cross-chapter causal chain

```text
Workload pressure
   ↓
Compute architecture
   ↔ Memory architecture
   ↔ Data movement and coordination
   ↔ Interconnect and scaling
   ↓
Programming model / ISA / compiler / runtime
   ↓
Workload mapping and observed performance
   ↺
Design and mapping trade-offs
```

The arrows are deliberately not a one-way pipeline: hardware and software choices constrain one another.

## Depth policy

Use three levels of depth:

- **Core principle:** include in the main text when it explains a recurring design problem across accelerators.
- **Representative mechanism:** explain one or two important implementations in enough detail to understand their trade-offs.
- **Microarchitectural detail:** link to a focused reference or appendix unless it changes the general architectural conclusion.

Do not create equal coverage for all vendors when the hardware abstractions are genuinely different. Do not add material merely to make a chapter longer.
