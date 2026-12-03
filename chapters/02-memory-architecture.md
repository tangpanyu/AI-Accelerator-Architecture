# 02. Memory Architecture — 存储架构

> **核心问题：** 计算单元需要的数据存在哪里？为什么存储系统必须在容量、带宽、延迟和访问粒度之间分层设计？

上一章讨论了计算单元如何执行工作。本章继续追问一个更基础的问题：**计算所需的操作数从哪里来？**

一颗芯片即使拥有很高的峰值算力，如果数据不能及时到达计算单元，计算资源就会等待。反过来，单纯扩大显存容量，也不保证访问速度或实际吞吐同步提升。

理解 Memory Architecture，首先要把三个经常混在一起的指标分开。

| 指标 | 它回答的问题 | 主要影响 |
|---|---|---|
| Capacity | 能同时容纳多少数据？ | 模型权重、KV Cache、工作集是否放得下 |
| Bandwidth | 单位时间能传输多少数据？ | 计算单元能否持续获得操作数 |
| Latency | 一次访问需要等待多久？ | 依赖链、随机访问和短任务的响应时间 |

三者相关，但不能互相替代。HBM 可以拥有很高的带宽和容量，但它仍然不是低延迟的片上 SRAM；一个很小的 Register File 可以提供极快的访问，却不可能容纳整个模型。

## 1. 为什么存储必须分层？

如果所有数据都放在离计算单元最近、速度最快的存储里，系统会非常昂贵：高速 SRAM 和 Register File 占用大量芯片面积，容量难以无限扩大；如果所有数据都放在容量更大的 HBM，计算单元又会频繁等待数据。

因此，架构设计不是寻找一种“最快的内存”，而是让不同层级承担不同任务：

- **Register File：** 保存正在执行的 Thread / Work-item 所需的操作数和中间结果。
- **On-chip SRAM：** 暂存一个执行组或一个计算 Tile 正在复用的数据。
- **Cache：** 自动保留近期或可能再次访问的数据，减少更远层级的访问。
- **HBM / GDDR：** 提供较大的设备级存储容量和较高的持续带宽。

可以把它理解成一个工作集逐渐展开的过程：最靠近计算单元的存储只容纳当前最活跃的数据，较远层级保存更大的数据集合。

但要注意：**Memory Hierarchy 不只是按速度排列的一座金字塔。** 不同层级还具有不同的访问范围、管理方式、数据粒度和物理位置。Register 是按 Thread 分配的；Shared Memory / LDS 是显式管理的片上 SRAM；Cache 由硬件管理；HBM 则由多个 Memory Controller 和通道共同服务。

## 2. 先区分四类存储机制

### 2.1 Register File：计算单元最近的操作数存储

Register 是执行指令时最直接使用的存储。编译器通常会把变量、临时值和计算中间结果分配到 Register 中。

它的特点是：

- **访问快：** 直接服务于执行 Pipeline，避免每次运算都访问更远的存储层级。
- **作用范围窄：** 从编程模型看，Register 通常属于单个 Thread 或 Work-item。
- **容量有限：** 一个 Thread 使用的 Register 越多，整个 SM / CU 能同时容纳的执行工作组通常越少。

这里有一个容易误解的地方：Register 是 Thread 私有的逻辑资源，不意味着芯片为每个 Thread 单独制造一块物理 Register。物理 Register File 是 SM / CU 内的有限资源，由多个驻留 Thread / Wavefront 共同使用。

因此，Register Pressure 不只是编译器问题，也会影响并发容量。Register 使用过多时，可能降低 Occupancy；如果寄存器需求超过硬件可分配范围，编译器还可能发生 Register Spilling。

**Spill 到 Local Memory 不等于放进了片上 SRAM。** 以 CUDA 为例，Local Memory 是每个 Thread 私有的地址空间，但它通常由设备内存支持，并通过 Cache 访问。这里的 Local 指访问作用域，而不是物理位置。

### 2.2 Scratchpad SRAM：由程序或编译器显式管理的片上存储

Scratchpad 是一块需要明确分配和管理的片上存储。程序或编译器决定把哪些数据搬进来、放在哪里、什么时候复用。

典型代表包括：

- NVIDIA：Shared Memory（SMEM）。
- AMD：Local Data Share（LDS）。
- Google TPU：VMEM（Vector Memory）和 SMEM（Scalar Memory）等公开编程空间。

Scratchpad 的价值在于数据复用。假设一个 GEMM Tile 中的 A、B 数据会被多个乘加操作重复使用，那么先把它们放到片上 SRAM，可以避免每次运算都重新从 HBM 读取。

它的代价是显式管理：需要考虑容量、布局、地址映射、同步，以及数据什么时候可以被覆盖。

### 2.3 Cache：由硬件管理的自动缓存

Cache 的目标是利用程序访问的局部性（Locality），自动保留可能再次访问的数据。

两种常见局部性：

- **Temporal Locality：** 刚访问过的数据，未来可能再次访问。
- **Spatial Locality：** 访问某个地址后，附近地址也可能很快被访问。

Cache 由硬件决定是否命中、何时填充、替换哪一块数据。程序通常不需要显式决定每一条 Cache Line 的存放位置。

Cache 的优点是降低软件管理负担，适合有规律或存在重复访问的场景；缺点是命中与替换行为不完全由程序控制，访问模式不合适时也可能产生 Cache Miss 或污染。

### 2.4 HBM / GDDR：设备级大容量存储

HBM 和 GDDR 属于设备外部的 DRAM。它们提供远大于片上 SRAM 的容量，并通过多个通道、Bank 和 Memory Controller 提供高带宽。

HBM 通过 3D 堆叠和宽接口实现很高的总带宽，但它依然需要经过 Memory Controller、片上互联和请求调度，访问延迟也远高于 Register 或片上 SRAM。

因此，HBM 的价值不是“像 Register 一样快”，而是在较大的容量下提供足够高的持续数据供给能力。

## 3. Cache 与 Scratchpad：两种不同的设计选择

它们都可能使用片上 SRAM，但管理方式完全不同。

| 对比 | Cache | Scratchpad（Shared Memory / LDS / VMEM） |
|---|---|---|
| 谁决定放什么数据 | 硬件根据访问行为自动决定 | 程序或编译器显式决定 |
| 数据是否需要显式搬运 | 通常不需要 | 通常需要 |
| 访问行为 | 受命中、替换和缓存策略影响 | 容量和布局可由程序更直接地控制 |
| 主要优势 | 编程简单，自动利用局部性 | 可规划数据复用和布局，行为更可控 |
| 主要代价 | 不保证命中，可能发生无效填充或替换 | 需要管理容量、数据搬运和同步 |

两者并不是非此即彼。现代加速器往往同时使用 Cache 和 Scratchpad，让它们分别解决自动局部性和显式数据复用的问题。

还有一个重要细节：NVIDIA CUDA Programming Guide 描述的 Unified Data Cache 为 L1 Cache 和 Shared Memory 提供物理资源，并允许在支持的架构上配置二者的资源分配。因此，不能简单把 NVIDIA 的 L1 和 Shared Memory 想象成永远完全独立的两块 SRAM。具体组织仍需限定 GPU 代际。

## 4. NVIDIA、AMD、Google：三种不同的存储组织方式

三家都需要解决相同的问题：让操作数靠近计算单元，同时保留足够大的设备级存储。但它们向软件暴露的存储空间和物理组织并不相同。

### 4.1 NVIDIA GPU：Register、Unified Data Cache、L2 与 Global Memory

CUDA 编程模型中常见的存储空间包括 Register、Local、Shared、Global、Constant 和 Texture。它们首先描述软件可见的访问作用域与语义，不能把这些名称全部当作独立的物理存储块。

从硬件组织看，CUDA Programming Guide 给出的概念模型是：

- 每个 SM 有自己的 Register File。
- 每个 SM 有 Unified Data Cache，为 L1 Cache 和 Shared Memory 提供物理资源。
- 更大的 L2 Cache 由 GPU 内多个 SM 共享。
- Global Memory 由 GPU 设备内存提供，通常由 HBM 或 GDDR 实现。

**官方原图：** NVIDIA CUDA Programming Guide 的 Figure 2（GPU Hardware Model）展示了 GPC、SM、SM 内部的 Register File / Unified Data Cache，以及 GPU Memory 的整体关系。[打开官方架构图与说明](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#gpu-hardware-model)。

这里要特别记住三个区别：

1. Register 是 Thread 私有的逻辑存储，Shared Memory 是 Block / Cluster 级协作存储。
2. L1 和 Shared Memory 在支持的架构上可以共享 Unified Data Cache 的物理资源。
3. L2 是跨 SM 共享的更大缓存，Global Memory 则是设备级 DRAM。

### 4.2 AMD CDNA：VGPR / SGPR、LDS、L1 / L2、Infinity Cache 与 HBM

AMD 的存储层级需要结合 CDNA 代际和 Chiplet 组织来理解。以 CDNA4 / MI350 系列为例：

- **VGPR / SGPR：** 分别保存 Work-item 相关的 Vector 状态和 Wavefront 共享的 Scalar 状态。
- **LDS：** 每个 CU 的显式寻址 Local Data Share，供 Work-group 内的 Work-item 共享和复用数据。
- **L1 Vector Data Cache：** 位于 CU 侧，服务向量内存访问。
- **L2 Cache：** 位于 XCD 内，汇聚该 XCD 内多个 CU 的流量。
- **Infinity Cache 与 Memory Controller：** 位于 IOD 侧，连接 XCD / Infinity Fabric 与 HBM。
- **HBM3E：** 提供设备级大容量存储。

AMD CDNA4 Whitepaper 的 Figure 2 展示 XCD 内部 CU、L1 和 L2 的组织；Figure 5 展示多 XCD、IOD、Infinity Cache、Memory Controller 和 HBM 的封装级关系。

**官方原图：** [Figure 2 — XCD 内部结构（PDF 第 5 页）](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf#page=5)；[Figure 5 — Multi-Die Memory and I/O System（PDF 第 10 页）](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf#page=10)。

CDNA4 的一些具体参数可以帮助理解各层级的职责，但必须限定代际：

- 每个 CU 的 LDS 为 160 KB，采用 64 个 Bank，每个 Bank 宽 4 Bytes。
- 每个 CU 的 Vector L1 Data Cache 为 32 KB；官方白皮书给出的 L1 Cache Line 为 128 Bytes。
- 每个 XCD 有共享的 4 MB L2 Cache。
- MI350 系列的 Infinity Cache 位于 IOD 侧，官方白皮书描述其为 256 MB 的共享 Memory-side Cache。

这些参数属于 CDNA4 / MI350 系列的实现示例，不能推广到所有 AMD GPU。

AMD 的一个重要特点是：存储层级和 Chiplet 组织直接关联。L2 不只是 CU 附近的缓存，也是 XCD 通往 Infinity Fabric 和 IOD 侧共享存储资源的入口。这个设计会影响跨 XCD 访问的成本，但具体拓扑和访问策略属于下一章的互联主题。

### 4.3 Google TPU：HBM、VMEM 与 SMEM

Google TPU 的存储模型不应强行套用成 CUDA 的 Register / L1 / Shared / L2 对照表。

在 Google JAX Pallas 的 TPU 编程模型中，最重要的几个 Memory Space 是：

- **HBM：** 容量大，保存 Kernel 输入和输出等设备级数据。
- **VMEM：** Vector SRAM，容量较小、访问较快，用于计算过程中的 Tile 和中间数据。
- **SMEM：** Scalar SRAM，适合 Scalar Unit 的控制和元数据访问。
- **Semaphore：** 用于异步操作和同步状态管理；它不是普通的数据缓存。

Pallas TPU Quickstart 明确展示了 HBM 与 VMEM 的关系：输入和输出 Ref 默认位于 HBM，计算使用 VMEM；数据需要先从 HBM 复制到 VMEM，计算完成后再写回 HBM。

**官方资料：** [JAX Pallas — TPU Memory Spaces](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html)；[TPU Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)。

这里要特别区分：Pallas 的 Memory Space 是软件可见的编程抽象。它告诉 Kernel 哪些操作在哪类存储上合法，以及编译器如何组织数据；不能仅凭这些名称推断 TPU 内部所有 Cache、Buffer 或物理 Bank 的完整实现。

## 5. Bank、Cache Line、Sector：为什么访问粒度很重要？

前面介绍的是“数据存在哪里”。接下来要看“多个线程同时访问时，硬件怎样组织这些请求”。

### 5.1 Bank：把存储拆成可并行访问的分区

Bank 是存储结构内部可以独立服务请求的分区。多个访问如果落在不同 Bank，就有机会并行完成；如果同一轮访问中，多个请求落到同一个 Bank，可能需要串行处理，这就是 Bank Conflict。

以片上 Scratchpad 为例：

```text
多个 Lane 发起访问
        ↓
地址映射到 Bank
        ↓
不同 Bank → 可以并行服务
同一 Bank 的不同地址 → 可能发生冲突并串行
同一地址的多 Lane 读取 → 某些架构支持 Broadcast
```

但 Bank 不是只存在于 LDS / Shared Memory。Cache、Memory Controller 和 DRAM 内部也可能有 Bank 或 Bank-like 分区，只是其组织和冲突语义不同。**不要把 Shared Memory 的 Bank Conflict 公式直接套用到 L1、L2 或 HBM。**

一个代际限定的例子：NVIDIA CUDA Best Practices Guide 描述，Compute Capability 5.x 及之后的 Shared Memory 使用 32 个 Bank，每个 Bank 每周期可提供一个 32-bit word 的带宽；AMD CDNA4 的 LDS 则是 64 个 Bank，每个 Bank 宽 4 Bytes。两者的 Bank 数量和地址映射规则并不相同。

参考：[NVIDIA Shared Memory Banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks)；[AMD CDNA4 ISA — LDS](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)。

### 5.2 Cache Line 与 Sector：一次请求究竟取多少数据？

Cache 不一定只围绕程序请求的那个字节工作。为了利用 Spatial Locality，硬件通常以一个块为单位填充或管理 Cache，这个块常被称为 Cache Line。

有些 Cache 又会把 Line 划分成更小的 Sector，让请求、有效状态或数据传输可以按子块组织。具体是否存在 Sector、Sector 的大小，以及它和 Cache Line 的关系，都取决于具体 Cache 层级和架构。

还要把它们和 Memory Transaction 区分开：

- **Memory Request：** Thread / Lane 发出的逻辑访问。
- **Coalesced Transaction：** 硬件把多个 Lane 的访问合并后形成的传输请求。
- **Cache Line：** Cache 管理或填充的数据块。
- **Sector：** 某些 Cache 结构中，Line 内部更小的管理或传输单元。
- **DRAM Burst：** DRAM 接口实际传输数据时采用的突发粒度。

这些粒度可能相互关联，但不能认为它们永远相等。

例如，当前 CUDA Programming Guide 描述 Global Memory 的访问会由 Warp 合并成 32-Byte Memory Transactions；AMD CDNA4 Whitepaper 则给出其 L1 Vector Data Cache 使用 128-Byte Cache Line。两者描述的层级和概念并不相同，不能直接据此比较“谁的 Cache Line 更大”。

参考：[NVIDIA Coalesced Global Memory Access](https://docs.nvidia.com/cuda/cuda-programming-guide/#coalesced-global-memory-access)；[AMD CDNA4 Architecture Whitepaper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)。

### 5.3 Coalescing：让多个线程的访问合并成更少的事务

假设一个 Warp 中相邻 Thread 访问相邻地址：

```text
Lane 0 → A[0]
Lane 1 → A[1]
Lane 2 → A[2]
Lane 3 → A[3]
  ...
Lane 31 → A[31]
```

这些访问有机会被合并为较少的连续 Memory Transactions。反过来，如果相邻 Lane 访问相距很远的地址，硬件可能需要发出更多事务，实际传输的数据量也可能远大于程序真正使用的数据量。

因此，Coalescing 关注的是一组线程的地址分布，而不是简单地问“这个地址是不是对齐”。对齐很重要，但连续性、访问宽度、跨越的事务边界同样重要。

## 6. Memory Controller 与 HBM：高带宽从哪里来？

HBM 并不是一块单体的大 SRAM。它由多个 DRAM Die 堆叠构成，并通过多个 Channel / Pseudo-channel 等并行资源提供高带宽。Memory Controller 负责接收请求、进行地址映射和请求调度，并协调对 DRAM 的访问。

从系统角度看，HBM 带宽来自大量并行通道和较宽的接口；而单次访问延迟仍受到 DRAM 时序、队列、控制器调度和互联路径影响。

这解释了一个经常出现的现象：

- 连续、规则、并发度足够的访问，可以接近很高的持续带宽。
- 随机、小粒度、依赖链很长的访问，即使总数据量不大，也可能受延迟和事务效率限制。

对于多 XCD / 多 Die 的架构，还需要考虑访问请求是否落在本地或远端的存储资源上。AMD CDNA4 的 MI350 系列就把部分 L2 放在 XCD，Infinity Cache 和 Memory Controller 放在 IOD；它的 NPS 模式还会改变 HBM 的分配与访问局部性。这部分会在第四章 Interconnect & Scaling 中进一步讨论。

## 7. 回到 AI Workload：容量、带宽和局部性分别意味着什么？

### GEMM / FFN：靠数据复用减少 HBM 流量

GEMM 的 Tile 计算会多次使用相同的 A、B 数据。如果每次乘加都重新从 HBM 读取操作数，数据流量会非常大。

因此，Kernel 会把当前 Tile 放进 Register 或片上 SRAM，在局部范围内重复使用。存储层级的作用不只是“快”，更重要的是让同一份数据被更多计算复用。

### Attention：KV Cache 让容量和带宽同时重要

推理阶段的 KV Cache 会随着 Batch Size 和上下文长度增长。容量决定能容纳多少序列和上下文；带宽决定 Decode 时读取这些 Key/Value 的速度。

因此，KV Cache 不只是一个“显存占用”问题，也会成为持续访存和带宽压力。更紧凑的数据类型可以减少存储 footprint 和读取字节数，但也要考虑精度、量化元数据和访问布局。

### MoE：不规则访问会削弱 Cache 与事务效率

MoE 的 Routing 和 Expert Dispatch 会产生不规则的访问模式。即使总数据量相同，不连续的地址、分散的 Expert 权重和跨设备访问也可能增加事务数量、降低局部性，并带来额外通信成本。

这说明 Memory Architecture 必须和 Workload 的访问模式一起分析，不能只看 HBM 的标称带宽。

## 8. 本章总结：不要把存储层级理解成速度排名表

本章最重要的结论是：

1. **Capacity、Bandwidth、Latency 是三个不同指标。** 容量大不代表访问快，带宽高也不代表单次访问延迟低。
2. **Register、Scratchpad、Cache、HBM 的差异不只是速度。** 它们还具有不同的作用范围、管理方式、访问粒度和物理位置。
3. **Cache 与 Scratchpad 解决的是不同问题。** 前者由硬件自动利用局部性，后者让程序或编译器显式规划数据复用。
4. **Bank、Cache Line、Sector、Transaction 不是同一个概念。** 必须说明具体存储层级和架构代际。
5. **真实性能取决于访问模式。** Coalescing、Bank Conflict、Cache Locality、Working Set 和 Memory Controller 调度都会影响有效带宽。

下一章进入 Data Movement & Coordination：当数据已经有了合适的存储位置，硬件和软件如何把它搬到计算单元，并让搬运与计算尽可能重叠？

## 原始资料与官方图

- NVIDIA：[CUDA Programming Guide — GPU Hardware Model / Figure 2](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#gpu-hardware-model)；[CUDA Best Practices — Shared Memory Banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks)。
- AMD：[CDNA4 Architecture Whitepaper — Figure 2（XCD）、Figure 3（GPU 组织）、Figure 5（Multi-Die Memory and I/O System）](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)；[CDNA4 ISA Reference Guide — LDS](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)。
- Google：[TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)；[JAX Pallas — TPU Quickstart / Memory Spaces](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html)；[Pallas TPU Details — SMEM](https://docs.jax.dev/en/latest/pallas/tpu/details.html)。

## 自测问题

1. 为什么 Capacity、Bandwidth、Latency 不能互相替代？
2. Register 是 Thread 私有的，是否意味着物理上每个 Thread 都有独立的 Register File？
3. CUDA Local Memory 为什么不能理解成片上 Local SRAM？
4. Cache 和 Scratchpad 的管理方式有什么本质区别？
5. NVIDIA Shared Memory 与 L1 为什么不能简单认为永远是两块独立 SRAM？
6. Bank Conflict、Cache Line、Sector 和 Coalesced Transaction 分别描述什么？
7. 为什么相同的数据量，连续访问和随机访问可能产生完全不同的有效带宽？
8. 在 Attention Decode 中，KV Cache 为什么同时受容量和带宽约束？
