# 01. Compute Architecture — 计算架构

> **核心问题：** 加速器如何把并行工作持续转化为有效计算吞吐？

本章不以记忆某颗芯片有多少个 Core 为目标，而是理解计算架构背后的设计选择：哪些工作适合专用硬件、并行任务如何组织和调度、延迟如何隐藏，以及为什么一个很强的矩阵计算单元仍然需要复杂的操作数供给路径。

## 1. 从 Workload 出发，而不是从芯片框图出发

AI workload 不是单一类型的计算。不同算子对计算资源的需求并不相同。

| Workload | 主要计算 | 其他重要工作 |
|---|---|---|
| GEMM / FFN | Matrix Multiply-Accumulate | 地址计算、量化/反量化、Activation、Reduction |
| Attention | Matrix Operations | Softmax、Reduction、Masking、KV Cache 访问 |
| MoE | Expert GEMM | Routing、Gather/Scatter、Dispatch、Communication |
| Embedding | 不规则 Lookup / Aggregation | Index 计算、Memory Access、Reduction |

如果芯片只追求矩阵计算峰值，遇到不规则访存、控制流、归约或通信占主导的 workload 时，实际效率仍可能很低。

因此，计算架构首先要回答：**哪些计算应该交给通用执行资源，哪些计算值得做成专用硬件？**

## 2. 三类计算：Scalar、Vector、Matrix

这三类是按照工作形态划分的概念，不代表每颗芯片都存在三个完全独立的物理单元。

### Scalar：处理控制和单值操作

典型工作包括 Loop Condition、Branch、Pointer Arithmetic、Address Calculation，以及一些每个执行组共享的控制操作。

### Vector：对多个数据元素执行相同操作

Vector 运算适合 Elementwise、Conversion、Comparison，以及部分 Reduction。SIMD（Single Instruction, Multiple Data）是表达这类并行操作的一种典型方式：一条向量指令作用于多个 Lane。

### Matrix：执行结构化的乘加运算

Matrix Engine 面向规则的矩阵乘加（Multiply-Accumulate）工作。它可以在较少的指令控制开销下，提供很高的计算吞吐和能效。

```mermaid
flowchart TB
    W[AI Workload] --> S[Scalar work<br/>control / address / branch]
    W --> V[Vector work<br/>elementwise / convert / reduce]
    W --> M[Matrix work<br/>tile-based multiply-accumulate]
    S --> G[General execution resources]
    V --> G
    M --> X[Specialized matrix engine]
```

这不是说 Scalar、Vector、Matrix 在物理上一定分离。它强调的是 workload 的不同计算形态，以及硬件是否为某种形态提供专门的数据通路。

## 3. 并行计算的几种组织方式

SIMD、SIMT、Wavefront 和 Systolic Array 经常一起出现，但它们不是同义词。它们描述的是不同层次的执行或编程抽象。

| 模型 | 基本思想 | 主要特征 |
|---|---|---|
| SIMD | 一条指令作用于多个数据 Lane | 向量宽度和 Lane 组织通常由架构/编译器显式处理 |
| SIMT | 程序员写 Thread，硬件把 Thread 组织成执行组 | 以 Thread 为编程抽象，同时需要考虑组内分支和执行效率 |
| Wavefront | 一组 Work-item 在向量执行资源上协同执行 | Lane Mask、Scalar/Vector 指令和寄存器分配共同影响执行 |
| Systolic Array | 数据在规则的 Processing Element 阵列中流动 | 通过阵列内的数据复用完成高吞吐矩阵计算 |

![NVIDIA Warp、AMD Wavefront 与 Google TPU MXU 的执行组织对比](../diagrams/compute/02-execution-organizations.svg)

<small>图 1-2：作者整理的跨厂商概念对照图。由于没有一张原厂图能在同一视角下表达三者，这里重新组织了信息；它不是任何一家的物理框图。Warp/Wavefront 是执行组，MXU 是矩阵计算单元，三者不属于同一层级。</small>

### 3.1 NVIDIA：SIMT 与 Warp

CUDA 的编程抽象是 Thread。Thread 被组织成 Thread Block，Thread Block 再被调度到 SM（Streaming Multiprocessor）上执行。

在 CUDA 编程模型中，32 个 Thread 组成一个 Warp。Warp 是重要的执行和调度粒度：Warp Scheduler 从可执行的 Warp 中选择工作，并向 SM 内相应的执行资源发射指令。

需要区分两件事：

- **Programming Model：** CUDA 向程序员描述 Thread、Warp、Thread Block 的组织关系。
- **Physical Implementation：** SM 内部的 Scheduler、Pipeline、Register File 和 Functional Unit 如何实现，会随 GPU 架构代际变化。

因此，Warp 是理解 NVIDIA GPU 执行模型的关键，但不能仅凭 CUDA 编程模型推断某一代 SM 的完整内部调度电路。

### 3.2 AMD：Wavefront、SALU 与 VALU

以 CDNA4 ISA 为例，一个 Wavefront 由 64 个 Work-item 组成。

- **SALU（Scalar ALU）：** 处理每个 Wavefront 共享的 Scalar 值，并承担控制流相关工作。
- **VALU（Vector ALU）：** 对各个 Work-item 对应的 Vector 值执行运算。
- **EXEC Mask：** 每个 Bit 对应一个 Work-item，用于控制当前 Vector 指令中哪些 Work-item 处于 Active 状态。

可以把它理解为：同一个 Wavefront 中，Scalar 操作处理组级控制和共享值，Vector 操作处理每个 Work-item 自己的数据。遇到分支时，EXEC Mask 控制哪些 Lane 参与后续 Vector 操作。

注意，64 是这里明确限定的 **CDNA4** 组织参数，不应不加区分地套用到所有 AMD GPU 或其他架构代际。

### 3.3 Google TPU：Systolic Array 与 TensorCore

Google TPU 的 TensorCore 是一个计算子系统，不是 NVIDIA Tensor Core 的另一种叫法。

根据 Google 公开的 TPU 架构文档，一个 TPU Chip 包含一个或多个 TensorCore；每个 TensorCore 包含一个或多个 MXU（Matrix Multiply Unit）、Vector Unit 和 Scalar Unit。

- **MXU：** 负责主要的矩阵乘加计算，采用 Systolic Array 组织。
- **Vector Unit：** 负责 Activation、Softmax 等通用向量计算。
- **Scalar Unit：** 负责控制流、地址计算和其他管理工作。

MXU 阵列规模随 TPU 代际变化，因此不应把某一代的阵列尺寸当成所有 TPU 的固定属性。

### 3.4 Systolic Array 为什么不同？

在 Systolic Array 中，数据沿着阵列的规则路径流动，Processing Element 在接收输入的同时执行乘加，并将部分结果传递给后续计算单元。

![Google TPU systolic array 中输入与权重矩阵的数据流动画](https://storage.googleapis.com/gweb-cloudblog-publish/original_images/Systolic_Array_for_Neural_Network_2g8b7.GIF)

<small>图 1-3：Google Cloud 对第一代 TPU systolic array 的原始动画，展示输入矩阵和权重矩阵如何在阵列中流动。该图发表于 2017 年，用于解释 systolic dataflow 概念；它不是当前 TPU 代际的物理布局图。来源：[An in-depth look at Google’s first TPU](https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu)，Figure: “Multiplying an input matrix by a weight matrix with a systolic array”。</small>

这类组织的关键是让数据在阵列内部被重复使用，减少反复从外部存储读取操作数的需求。代价是计算形状、数据到达顺序和阵列利用率需要被仔细管理；阵列启动、稳态和排空阶段也会影响小任务的效率。

## 4. 三家架构的共同问题与不同答案

三家都要处理通用计算、矩阵计算和控制工作，但它们选择的执行组织并不相同。

| 对比维度 | NVIDIA GPU | AMD CDNA4 | Google TPU |
|---|---|---|---|
| 主要组织单元 | SM | CU（Compute Unit） | TPU TensorCore 子系统 |
| 典型并行组织 | Thread / Warp | Work-item / Wavefront | 编译器映射的计算块与专用执行单元 |
| 通用计算 | SM 内多种执行 Pipeline | SALU / VALU 等 | Vector Unit / Scalar Unit |
| 矩阵计算 | Tensor Core | MFMA 等 Matrix Instructions | MXU Systolic Array |
| 关键软件映射问题 | Warp、Register、Operand Feeding | Wavefront、VGPR/SGPR、LDS、Matrix Fragment | MXU 数据流、Memory Space、Compiler Mapping |

表格只用于建立比较坐标，不代表这些单元可以一一对应。特别是 TPU TensorCore 是比 NVIDIA Tensor Core 更大的系统级计算子系统。

## 5. 为什么有计算单元还不够？

计算单元只有在拿到足够的独立工作和操作数时，才能接近其峰值吞吐。

一个抽象的执行过程可以表示为：

```text
Work becomes ready
        ↓
Dependencies / synchronization are satisfied
        ↓
Scheduler selects eligible work
        ↓
Operands are delivered to execution resources
        ↓
Instruction executes
        ↓
Result becomes available to dependent work
```

当某个 Warp 或 Wavefront 因数据依赖而等待时，如果硬件还有其他可执行的工作，就可能切换到其他工作继续发射指令，从而隐藏部分延迟。这就是 Thread-Level Parallelism（TLP）对 GPU 吞吐的重要性。

另一方面，一个 Thread 或 Warp 内部也可能存在多个互相独立的指令，可以通过 Instruction-Level Parallelism（ILP）让不同操作重叠执行。

这里有三个容易混淆的概念：

- **Occupancy：** 描述相对于硬件上限，当前驻留了多少 Warp/Wavefront。它反映并发容量，不直接等于执行单元利用率。
- **TLP：** 同时保有多个可供调度的执行组，用其他工作隐藏某个执行组的等待。
- **ILP：** 在一个执行流中寻找相互独立的指令，减少数据依赖造成的空闲。

高 Occupancy 不保证高利用率；低 Occupancy 也不一定意味着性能差。关键是当前瓶颈是否有足够的独立工作可以覆盖。

## 6. Matrix Engine 会把问题推向数据供给

Matrix Engine 提高了单位时间内的计算需求：它越快，就越需要持续获得正确布局的 A/B 操作数，并及时写回或累加结果。

因此，矩阵计算的性能不是一个孤立的 Compute 问题，而是下面这条链路共同决定的：

```mermaid
flowchart LR
    W[Logical matrix tile] --> C[Compiler mapping]
    C --> S[Operand staging]
    S --> F[Operand delivery / layout]
    F --> M[Matrix engine]
    M --> A[Accumulator / result]
```

这条链路中任何一处跟不上，都可能让矩阵计算单元等待：

- Tile 太小，可能无法充分利用矩阵计算单元。
- Operand Layout 不合适，可能增加数据重排或搬运成本。
- Register / SRAM 容量不足，可能限制 Tile 大小或 Pipeline 深度。
- 数据搬运无法与计算重叠，可能让计算单元出现空泡。
- Compiler 没有生成合适的 Matrix Instruction，硬件能力就无法被利用。

这也是为什么不同厂商的 Matrix Engine 必须结合各自的存储、搬运和编译器模型一起理解。

## 7. 设计取舍：通用性、专用化与利用率

计算架构的选择不是单纯追求更多计算单元，而是在多个目标之间权衡：

- **Specialization vs Flexibility：** 专用矩阵单元可以提高特定计算的吞吐和能效，但适用范围更窄，也对数据布局和供给方式提出更强约束。
- **Parallelism vs Resource Cost：** 更多驻留 Warp/Wavefront 有助于隐藏延迟，但 Register File、Local Memory 等资源有限。
- **Array Size vs Utilization：** 更大的矩阵阵列能提高峰值吞吐，但小规模或形状不匹配的任务可能无法充分填满阵列。
- **Hardware Scheduling vs Compiler Responsibility：** 硬件和编译器可以在不同程度上承担调度与映射复杂度；这会影响硬件复杂性、软件可控性和可移植性。

### 本章小结

计算架构要解决的不是简单的“有多少个计算单元”，而是：

1. Workload 中有哪些不同形态的计算？
2. 硬件如何组织并调度这些并行工作？
3. 如何利用 TLP 和 ILP 隐藏依赖与执行延迟？
4. 如何持续向 Matrix Engine 提供正确的操作数？
5. 专用化带来的吞吐收益，是否值得它在灵活性和资源上的代价？

下一章转向 Memory Architecture：计算单元需要的数据从哪里来，为什么存储层级会成为决定有效吞吐的关键。

## 参考资料

- [NVIDIA CUDA Programming Guide — Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)：SM、Thread Block、Warp、SIMT 与 Tile Programming。
- [AMD CDNA4 Instruction Set Architecture](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)：Wavefront、SALU、VALU、EXEC Mask 等定义。本文中的 64 Work-item 结论限定于 CDNA4。
- [Google Cloud TPU Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)：TensorCore、MXU、Vector Unit、Scalar Unit 及 TPU 系统组织。

## 自测问题

1. 为什么 Matrix Engine 的峰值 FLOPS 不等于 GEMM 的实际吞吐？
2. SIMD 和 SIMT 的主要区别是什么？
3. 为什么不能把 NVIDIA Warp、AMD Wavefront 和 TPU MXU 当成同一层次的概念？
4. Occupancy、TLP 和 ILP 分别描述什么？
5. 为什么 Matrix Engine 的设计必须和 Operand Feeding、存储及 Compiler Mapping 一起考虑？
