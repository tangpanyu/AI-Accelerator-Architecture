# Study Roadmap

This roadmap defines the conceptual structure. It is organized by architectural problem; vendor-specific mechanisms appear inside the relevant topic.

## 01. Accelerator systems and design objectives

**Question:** What is the accelerator optimizing, and at what system level?

- Workload characteristics: dense, sparse, regular, irregular, compute-heavy, memory-heavy, communication-heavy.
- Latency, throughput, goodput, utilization, efficiency.
- FLOPS, operations per byte, bandwidth, capacity, energy, area, cost.
- Accelerator, die, chiplet, package, board, host, node, slice, pod, cluster.
- Scale-up vs scale-out; local vs remote resources.
- Training, prefill, decode, recommendation, embedding, MoE.

Compare NVIDIA GPU platforms and NVLink systems, AMD Instinct package/XCD/IOD and Infinity Fabric systems, and Google TPU chip/package/VM/slice/Pod organization.

## 02. Compute architecture and execution models

**Question:** How does the machine execute scalar, vector, and matrix work?

- Scalar, vector, and matrix execution resources.
- SIMT, SIMD/wavefront, systolic arrays.
- SM, CU, TensorCore, MXU and specialized engines.
- Warp/wave organization, scheduling, issue, dispatch, dependency tracking.
- Register files, occupancy, ILP, TLP, latency hiding.
- Matrix instructions, accumulator paths, precision and conversion.
- Fixed-function engines vs programmable execution.

Compare NVIDIA SM, warp schedulers and Tensor Cores; AMD CU/Wavefront, VALU/SALU and MFMA/WMMA; Google TensorCore, MXU, VPU, Scalar Unit and specialized engines.

## 03. Memory hierarchy and data locality

**Question:** Where does data reside, how is it addressed, and how is it reused?

- Register files and operand storage.
- Software-managed SRAM vs hardware-managed caches.
- L1, L2, cache slices, memory partitions/controllers.
- LDS, shared memory, VMEM, SMEM.
- HBM, GDDR and host memory.
- Cache line, sector, request, bank, burst, row, channel.
- Address mapping, locality, coalescing, conflicts, partition balance.
- Capacity vs bandwidth vs latency; working sets and reuse.

Compare NVIDIA register/shared/L1/L2/HBM, AMD VGPR/SGPR/LDS/cache/HBM, and TPU VREG/SREG/VMEM/SMEM/HBM. Keep software-visible spaces distinct from unpublished physical bank mappings.

## 04. Data movement and asynchronous execution

**Question:** How does data arrive at the compute unit while useful work continues?

- Load/store paths and copy engines.
- DMA and bulk tensor movement.
- TMA, asynchronous copy, LDS movement, TPU DMA/VMEM staging.
- Producer/consumer pipelines.
- Barriers, fences, async proxies, completion semantics.
- Double buffering and multi-stage pipelines.
- Multicast, distributed shared memory, remote copy.
- Address generation and descriptor-based movement.

Compare NVIDIA TMA/cp.async/mbarrier, AMD global-to-LDS and generation-specific asynchronous mechanisms, and TPU HBM-to-VMEM DMA/Pallas pipelining. Compare semantics, not just API names.

## 05. On-chip fabric and multi-chip systems

**Question:** How are compute units, memory partitions, dies, and devices connected?

- Crossbar, NoC, on-chip fabric and routing.
- Compute-to-cache and compute-to-memory paths.
- Die-to-die links and chiplet organization.
- HBM placement and attachment.
- PCIe, CXL, NVLink/NVSwitch, Infinity Fabric, ICI, OCS, DCN.
- Topology, hop count, bisection bandwidth, contention.
- Collectives, all-reduce, all-gather, all-to-all.
- Scale-up and scale-out boundaries.

Compare NVIDIA GPU internal fabric/NVLink/NVSwitch, AMD XCD/IOD/Infinity Fabric, and Google D2D/ICI/torus/OCS/Boardfly. Distinguish logical device meshes from physical networks.

## 06. ISA and hardware programming models

**Question:** What operations and synchronization semantics does hardware expose?

- ISA vs virtual ISA vs high-level programming model.
- Instruction semantics, operand layout, data types and precision.
- Matrix, vector, memory, synchronization and control instructions.
- PTX vs SASS; AMDGPU ISA; public TPU programming abstractions.
- Memory ordering, barriers, async completion and visibility.
- Descriptors, layouts and compiler-visible constraints.

Compare NVIDIA PTX/SASS and CUDA, AMD CDNA ISA/LLVM intrinsics and HIP, and Google Pallas/Mosaic with publicly documented TPU execution abstractions. Do not imply a public TPU assembly interface equivalent to PTX where none is documented.

## 07. Compiler, runtime and driver

**Question:** How does a program become executable work on the device?

- Framework graph and tensor IR.
- HLO/StableHLO, MLIR, LLVM IR and vendor-specific IR boundaries.
- Tiling, layout assignment, fusion, vectorization and memory planning.
- Instruction selection, scheduling, register allocation and code generation.
- Linking, code objects and executable loading.
- Runtime queues, command submission, dispatch and synchronization.
- Memory allocation, mapping, page tables and device management.
- Profiler/debugger interfaces and observability.

Compare CUDA compiler/toolchain and CUDA Runtime/Driver; Clang/LLVM AMDGPU, HIP, ROCr/HSA/KFD; and JAX/XLA/Shardy/Mosaic/PJRT plus TPU runtime boundaries.

## 08. Workloads and hardware–software co-design

**Question:** Given a real workload, which hardware and software choices determine its performance?

Workload families:
- GEMM and batched GEMM.
- FFN and fused MLP.
- Attention and KV-cache access.
- Embedding and sparse/irregular access.
- MoE dispatch, expert GEMM and communication.
- Training vs prefill vs decode.

Analysis dimensions:
- Arithmetic intensity and roofline.
- Tile shape, data reuse and layout.
- Compute utilization and instruction issue.
- Memory traffic, locality and outstanding requests.
- Pipeline overlap and synchronization.
- Communication volume, topology and collective latency.
- Precision, quantization and capacity.
- Power, energy and cost.

The synthesis should explain why a workload maps differently across architectures, separate algorithmic/compiler/runtime/microarchitectural/system bottlenecks, and state which changes are software choices versus hardware requirements.

## Cross-chapter dependency

```text
01 System goals
   ├── 02 Compute
   ├── 03 Memory
   ├── 04 Data movement
   └── 05 Interconnect
          ↓
06 ISA and programming model
          ↓
07 Compiler / runtime / driver
          ↓
08 Workload mapping and co-design
          ↺ feeds evidence back into 01–07
```

This is a conceptual dependency graph, not a claim that hardware design happens in a strictly linear order.
