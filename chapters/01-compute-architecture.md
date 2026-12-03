# 01. Compute Architecture — 计算架构

> **核心问题：** 一颗 AI 加速器如何组织计算资源、安排并行工作，并让不同类型的执行单元持续做有用的计算？

本章不是把 Scalar、Vector、Matrix、Warp、Wavefront、Tensor Core 等名词排在一起介绍。我们要建立一张真正能用于分析芯片的计算地图：从一个 Workload 开始，沿着软件可见的执行层级，追到硬件计算单元、调度机制和矩阵计算阵列，最后解释为什么峰值算力不等于实际吞吐。

## 本章范围与比较对象

为了避免把不同年代、不同产品的结构混在一起，本章使用三组有代表性的公开资料：

| 厂商 | 代表架构 | 本章观察重点 |
|---|---|---|
| NVIDIA | Hopper / H100（SM90） | SM、Warp Scheduler、CUDA Core、Tensor Core、Warp-level / Warpgroup MMA |
| AMD | CDNA 4 / MI350 系列 | CU、Wavefront、SALU / VALU、SIMD、MFMA、Matrix Core |
| Google | TPU v6e / TPU7x（Ironwood）及公开的 Pallas 模型 | TensorCore、MXU、VPU、Scalar Unit、Systolic Array、compiler-managed execution |

这不是同一时间点、同一功耗等级或同一产品定位的跑分对比。选择它们是因为各自的公开资料能够代表三种不同的计算组织方式。涉及具体数量和能力时，必须限定到相应代际。

学完本章，应该能够回答：

1. 为什么 AI 加速器既需要通用执行资源，也需要专用矩阵计算单元？
2. NVIDIA 的 Thread / Warp / CTA、AMD 的 Work-item / Wavefront / Workgroup、Google TPU 的 program / tile / TensorCore 分别处于什么层级？
3. Warp Scheduler 和 Wavefront Scheduler 在解决什么问题？TPU 为什么没有直接照搬 GPU 的 Warp Scheduler 模型？
4. Tensor Core、MFMA Matrix Core 和 TPU MXU 分别怎样执行矩阵乘加？
5. 为什么矩阵单元的峰值吞吐很高，实际 GEMM 仍然可能跑不满？

本章只讨论计算组织和执行机制。Register File、LDS、Shared Memory、VMEM 的完整存储设计放在第二章；TMA、DMA、异步搬运和 Pipeline 放在第三章；Compiler 的详细 lowering 和 code generation 放在第五章。

---

## 1. 从 Workload 看计算架构：不是所有操作都适合一种执行单元

先看一个 Transformer block。它并不是从头到尾都在做矩阵乘法：

| 计算阶段 | 主要操作 | 计算形态 |
|---|---|---|
| QKV / Output Projection | GEMM | 大量规则的 Matrix Multiply-Accumulate |
| RMSNorm / LayerNorm | Reduction、Elementwise | Vector 为主，伴随 Scalar 控制 |
| RoPE | Sin / Cos、Multiply、Add | Vector / Special Function |
| Attention | QKᵀ、PV、Softmax | Matrix 与 Vector / Reduction 混合 |
| FFN | Gate / Up / Down Projection、Activation | GEMM + Vector |
| MoE Routing | Top-k、Index、Gather / Scatter | Scalar 控制、Vector、Irregular Memory Access |

这说明一个 AI workload 是多种计算形态的组合。若芯片只有通用 ALU，矩阵乘法可能需要大量指令才能完成；若芯片只有矩阵阵列，Norm、Softmax、Routing、地址计算等工作又没有合适的执行资源。

因此，计算架构的第一个设计问题是：**哪些计算应该保留在通用执行管线中，哪些计算值得用专用硬件加速？**

### 1.1 Scalar、Vector、Matrix 是计算形态，不是三种固定的物理模块

**Scalar work** 通常处理单个值或控制决策，例如循环边界、分支条件、指针和地址计算。

**Vector work** 对一组数据元素执行相同或相似的操作，例如 Elementwise、Conversion、Comparison 和部分 Reduction。

**Matrix work** 处理结构化的矩阵乘加。对 GEMM 来说，核心运算可以写成：

\[ C_{M\times N} \leftarrow A_{M\times K} B_{K\times N} + C_{M\times N} \]

如果把它拆成单个输出元素，就是重复执行 FMA：

\[ C_{ij} \leftarrow C_{ij} + A_{ik}B_{kj} \]

区别在于：普通 FMA 一次处理一个标量结果；Matrix Engine 把一组乘加组织成一个矩阵操作，在更高的并行度和更低的控制开销下完成大量 MAC。

但不要据此认为每颗芯片都一定有三个互相独立的 Scalar / Vector / Matrix 物理单元。它们首先是 workload 的分类；具体硬件如何组织，取决于架构设计。

### 1.2 为什么专门做 Matrix Engine？

矩阵乘法有很强的规则性：

- 运算结构固定，都是乘法与累加。
- A、B 的数据可以在多个输出元素之间复用。
- 一个 Tile 内存在大量独立的 MAC 操作。
- 对 AI 常用的低精度数据类型，可以用更紧凑的乘法器和更高的并行度。

这些特点适合做成专用计算阵列。专用单元可以减少通用指令解码、寻址和控制开销，并提高单位面积、单位功耗下的计算吞吐。

代价也很明显：Matrix Engine 对数据类型、矩阵形状、操作数布局和数据供给有更强约束。它不是一个可以替代所有 ALU 的万能单元。

---

## 2. 先把并行执行模型分清楚

SIMD、SIMT、Wavefront 和 Systolic Array 经常被放在同一张表里，但它们并不处于同一概念层级。

| 概念 | 它描述什么 | 关键问题 |
|---|---|---|
| SIMD | 一条指令如何作用于多个数据 Lane | 多个元素如何共享同一条指令？ |
| SIMT | 程序员如何表达大量 Thread，以及硬件如何把 Thread 组织成执行组 | Thread 的状态和控制流如何被组织？ |
| Warp / Wavefront | GPU 硬件调度和执行的线程组 | 哪一组工作在当前周期具备发射条件？ |
| Systolic Array | 矩阵操作数如何在空间阵列中流动 | 如何在计算阵列内部复用数据？ |

尤其要记住：**AMD Wavefront 不是与 SIMD 并列的另一种向量计算原理；它是 AMD GPU 的 Work-item 执行组。Systolic Array 则是矩阵计算的数据流组织方式，和 Warp / Wavefront 不是同一层级的概念。**

### 2.1 SIMD：一条指令处理多个 Lane

SIMD（Single Instruction, Multiple Data）描述的是指令与数据 Lane 的关系。一条向量指令可以在多个 Lane 上执行，每个 Lane 处理不同的数据元素。

例如：

```text
Vector instruction:  y = a + b

Lane 0: y[0] = a[0] + b[0]
Lane 1: y[1] = a[1] + b[1]
Lane 2: y[2] = a[2] + b[2]
  ...
Lane N: y[N] = a[N] + b[N]
```

这里的重点是：指令只描述一次加法操作，但它在多个 Lane 上产生不同的数据结果。实际架构中的向量宽度、寄存器组织和执行周期数由硬件决定。

### 2.2 NVIDIA：SIMT 编程模型与 Warp 执行组

CUDA 让程序员以 Thread 为基本编程对象。多个 Thread 组成 Thread Block，多个 Thread Block 组成 Grid。

在 NVIDIA GPU 上，32 个 CUDA Thread 组成一个 Warp。Warp 是硬件调度的重要粒度：Warp Scheduler 从驻留在 SM 中的 Warps 里选择满足条件的 Warp，向执行管线发射指令。

```text
Grid
 └── Thread Blocks / CTAs
      └── Threads
           └── 每 32 个 Threads 组成一个 Warp
```

一个 Thread 有自己的寄存器状态和逻辑执行位置；Warp 则让硬件可以把一组 Thread 的指令作为一个执行单位来管理。遇到分支时，Warp 内不同 Thread 可能走不同路径，硬件需要通过 Active Mask / Predication 等机制处理不同路径的执行。

SIMT 的价值是让程序员用 Thread 的方式表达并行计算，而不是手工编写每条 SIMD 向量指令。代价是程序员仍然要理解 Warp Divergence、Memory Coalescing、Register Pressure 和 Warp Scheduling 对性能的影响。

### 2.3 AMD：Work-item、Wavefront 与 SIMD16

AMD Instinct 的 HIP 编程模型也使用 Thread / Work-item 的表达方式，但硬件执行时会把 Work-item 组织成 Wavefront。

以 CDNA4 为例：

- 一个 Wavefront 包含 64 个 Work-item。
- 一个 Workgroup 可以包含多个 Wavefront；CDNA4 ISA 规定一个 Workgroup 最多可包含 16 个 Wavefront。
- CU 内有多个 SIMD Vector Processor；ROCm Compute Profiler 对 CDNA / CDNA4 的 VALU 组织描述为四个 16-wide SIMD。
- Wavefront 的 Vector 指令由 EXEC Mask 控制哪些 Work-item 参与执行。

可以把一个 64-wide Wavefront 理解为一组共享执行流的 64 个 Work-item，而不是 64 个完全独立的标量 CPU 核心。具体指令如何映射到 SIMD、寄存器和执行周期，要结合 CDNA 代际和指令类型理解。

AMD 还把 Scalar 与 Vector 工作区分得更显式：

- **SALU（Scalar ALU）：** 处理 Wavefront 共享的 Scalar 值，并承担控制流相关操作。
- **VALU（Vector ALU）：** 处理每个 Work-item 对应的 Vector 数据。
- **EXEC：** 64-bit 执行掩码，每一位对应一个 Work-item，控制 Vector 指令中哪些 Lane 生效。

这和 NVIDIA 的 SIMT 模型有相似之处，但不能简单认为 Wavefront 就是一个“64-thread 版 Warp”。两者的寄存器组织、调度结构、执行管线和指令语义都不同。

### 2.4 Google TPU：编译器映射的计算块与 Systolic Array

Google TPU 没有照搬 CUDA 的 Thread / Warp / CTA 执行模型。对 Pallas TPU 来说，程序员表达的是 Grid、Program、BlockSpec 和 Memory Space；编译器负责把这些工作映射到 TensorCore 内的 Scalar Unit、VPU 和 MXU。

这意味着 TPU 的程序表面上可以保持顺序语义，但硬件内部的 MXU、VPU 和异步数据搬运单元可以在编译器安排下重叠工作。**程序看起来是单线程，不代表芯片一次只能执行一件事。**

而 MXU 使用 Systolic Array：操作数不是简单地由一组 Thread 分别发射普通 FMA，而是按照阵列的数据流在 Processing Elements（PE）之间传播和复用。

---

## 3. 计算单元内部到底有什么？

理解执行模型之后，再看芯片内部的计算组织。这里最容易犯的错误是把 NVIDIA SM、AMD CU、Google TensorCore 当成三个可以一一对应的“核心”。它们的职责和内部层级并不相同。

### 3.1 NVIDIA Hopper：SM 是通用执行资源与专用加速单元的组合

NVIDIA 官方 Hopper Architecture In-Depth 的 Figure 4 给出了 H100 / GH100 的 SM 结构。

![NVIDIA 官方 H100 SM 架构图（Hopper Figure 4）](https://developer-blogs.nvidia.com/wp-content/uploads/2022/03/H100-Streaming-Multiprocessor-SM-625x869.png)

<small>图 1-1：NVIDIA Hopper / GH100 SM 官方框图。来源：NVIDIA, <a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">Hopper Architecture In-Depth</a>, Figure 4。该图是 H100 的架构代际图，不应直接当成 Blackwell 或后续 GPU 的 SM floorplan。</small>

从这张图可以读出几个关键关系：

1. 一个 H100 SM 被划分为四个 processing partitions。每个 partition 有自己的 Warp Scheduler、Dispatch、Register File 和多种执行资源。
2. 每个 partition 中包含整数、浮点、Tensor Core、Load/Store 和 Special Function 等执行管线。
3. SM 级别还有共享资源，例如 L1 Data Cache / Shared Memory，以及 Hopper 新增的 TMA。
4. Warp Scheduler 并不是直接“调度一个 CUDA Thread 到一个 CUDA Core”；它选择一个满足发射条件的 Warp，再把指令送往对应的执行资源。

这也解释了为什么 SM 不能简单理解为一堆 CUDA Core：它是一个完整的执行子系统，包含线程调度、寄存器、不同类型的执行管线和片上数据资源。

**SM 的职责可以概括为：** 接收被分配到这里的 CTA，维护驻留 Warps 的状态，选择可执行指令，并把不同指令分派到合适的执行管线。

这里先不展开 Shared Memory、TMA 和 L1 的数据路径，它们分别属于第二章和第三章；本章只关注它们与计算管线处于同一个 SM 执行环境这一事实。

### 3.2 AMD CDNA4：CU 是多条执行管线组成的计算单元

AMD 的 Compute Unit（CU）同样不是单一的 Vector ALU。它由多个可以并行工作的执行管线组成，包括 Scalar、Vector、Matrix、Memory、LDS 和调度相关资源。

**官方原图：** AMD CDNA4 ISA Reference Guide 的 Figure 2（Shared Memory Hierarchy，PDF 第 14 页）展示了 Compute Unit、SIMD、VGPR、SGPR、SALU、VALU、L1 和 LDS 的关系：[打开 AMD CDNA4 ISA Figure 2](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=14)。

结合 AMD ROCm Compute Profiler 对 CDNA / CDNA4 的执行管线说明，可以这样理解一个 CU：

- **SIMD / VALU：** 负责大量 Vector 算术。CDNA4 的 VALU 由四个 16-wide SIMD Processor 构成。
- **SALU：** 负责 Scalar 运算与控制流。
- **VGPR：** 保存各 Work-item 的 Vector 数据。
- **SGPR：** 保存 Wavefront 共享的 Scalar 状态和相关控制数据。
- **Matrix Core / MFMA：** 执行矩阵乘加指令；MFMA 的操作数和结果按照 Wavefront 的 Lane / Register Layout 分布。
- **LDS：** CU 内 Workgroup 可显式访问的 Local Data Share。
- **Scheduler：** 在 CU 上驻留的 Wavefront 中选择可执行工作，并向相应管线发射指令。

注意，VGPR / SGPR 是逻辑寄存器类别，物理 Register File 的分区和资源分配还受到 SIMD 组织影响。Matrix 指令也不是“64 个 Lane 各自独立算一小块就结束”：它有专门的矩阵运算语义，结果分布在指定的累加器寄存器布局中。

### 3.3 Google TPU：TensorCore 是一个 Compute Subsystem

Google 的 TensorCore 和 NVIDIA 的 Tensor Core 只是名字相似，架构层级完全不同。

![JAX Scaling Book 的 TPU TensorCore 抽象图](https://jax-ml.github.io/scaling-book/assets/img/tpu.png)

<small>图 1-2：JAX Scaling Book 对 TPU TensorCore 的教学抽象。它用于解释计算与存储空间的关系，不是 Ironwood 的物理 floorplan。来源：[How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)。</small>

Google Cloud 的 TPU 架构文档说明，一个 TPU Chip 包含一个或多个 TensorCore；一个 TensorCore 包含一个或多个 MXU、一个 Vector Unit 和一个 Scalar Unit。

- **MXU（Matrix Multiply Unit）：** 提供主要的矩阵乘加吞吐，采用 Systolic Array 组织。
- **VPU（Vector Processing Unit）：** 处理向量计算，例如 Elementwise、Activation 和部分 Reduction。
- **Scalar Unit：** 处理 Scalar 运算、控制和地址相关工作。

JAX Pallas 的公开硬件模型还描述了 VREG / SREG，以及 VMEM / SMEM 等软件可见的存储空间。计算单元可以异步工作，但执行安排由 TPU Compiler 管理，因此程序员看到的程序语义可以是顺序的。

这也是 TPU 与 GPU 的重要区别：GPU 通常把大量 Thread / Warp 的调度暴露为编程模型的重要组成部分；TPU 则更强调由编译器把程序块映射到专用计算单元，并安排这些单元之间的异步协作。

---

## 4. Scheduler：为什么需要调度，而不是让一个 Warp 一直执行到底？

计算管线的延迟并不短。一次指令可能依赖之前的计算结果，也可能等待数据从更远的存储层级返回。如果硬件只能等当前执行组完成，计算单元就会出现大量空闲周期。

GPU 的基本思路是：**同时保留多个执行组的状态；当一个执行组暂时不能继续发射时，调度器选择另一个已经准备好的执行组。**

### 4.1 NVIDIA Warp Scheduler：从 Resident 到 Eligible，再到 Issued

在 NVIDIA Nsight Compute 的 Scheduler Statistics 中，常用的概念是：

- **Theoretical Warps：** 根据 Kernel Launch 和硬件限制，理论上可以进入调度池的 Warp 数量上限。
- **Active / Resident Warps：** 当前驻留在 SM / Subpartition 上的 Warps。
- **Eligible Warps：** 指令已准备好、依赖已满足、执行资源可用，因而能够发射的 Warps。
- **Issued Warp：** Scheduler 本周期实际选择并发射指令的 Warp。

可以把一个周期内的选择过程抽象成：

```text
Resident Warps
      ↓ 检查指令依赖、Barrier、执行资源
Eligible Warps
      ↓ Scheduler 选择
Issued Warp
      ↓ 指令进入对应 Pipeline
执行结果 / 依赖更新
```

如果一个 Warp 因 Long Scoreboard、Execution Dependency 或 Barrier 等原因暂时不能发射，Scheduler 可以选择其他 Eligible Warp。只有当没有合适的 Eligible Warp，或者目标 Pipeline 本身不可用时，才会出现真正的发射空槽。

这解释了一个重要区别：**Warp Stall 计数高，不等于 GPU 一定没有有效工作。** 如果同时有足够的 Eligible Warps，等待可能已经被隐藏；反过来，Active Warps 很多但 Eligible Warps 很少，说明驻留并发并没有转化成可发射工作。

### 4.2 AMD Wavefront Scheduler：在 CU 内选择可执行 Wavefront

AMD CU 同样需要在多个 Wavefront 之间进行调度。ROCm Compute Profiler 的 CDNA 管线文档把 Scheduler 描述为负责 CU 上 Wavefront 的仲裁与指令发射。

它需要考虑的执行类别包括：

- VALU：Vector Arithmetic
- VMEM：Vector Memory
- SALU / SMEM：Scalar Arithmetic / Scalar Memory
- LDS：Local Data Share
- Branch：分支控制

不同类别的指令可能进入不同执行管线，因此 CU 的吞吐不能只用“每周期执行多少条 Vector 指令”描述。某些资源可以并行工作，某些指令之间则存在依赖或资源冲突。

AMD 的 Wavefront 也可以因为依赖或内存访问而等待；如果其他 Wavefront 已经准备好，Scheduler 就可以切换到它们。这个机制与 NVIDIA 的 TLP 有共同目标，但具体调度单位、寄存器分配粒度和管线结构并不相同。

### 4.3 Google TPU：更多调度责任由 Compiler 承担

TPU 不应该被描述成“没有 Scheduler”。更准确地说，它没有向程序员暴露与 CUDA Warp Scheduler 同样的 Thread-group 调度模型。

在 Pallas TPU 的公开模型中，程序的主执行流可以保持顺序语义，而 MXU、VPU 以及异步数据搬运操作由 TPU Compiler 安排，在后台并行推进。

因此，TPU 的关键问题不是“当前哪个 Warp Eligible”，而是：

- 当前 Program / Tile 如何映射到 TensorCore？
- MXU、VPU、Scalar Unit 各自承担哪些工作？
- 哪些操作可以异步执行？
- Compiler 如何保证数据依赖和同步正确，同时尽可能重叠不同单元的工作？

这是一种不同的控制和执行组织方式，不能简单拿 GPU 的 Active Warp / Eligible Warp 指标去衡量。

---

## 5. Matrix Engine：Tensor Core、MFMA、MXU 到底有什么不同？

三家都提供专门的矩阵计算能力，但其硬件粒度、指令接口和数据流组织方式并不相同。

先把共同的数学操作写出来：

\[ D_{M\times N} = A_{M\times K}B_{K\times N} + C_{M\times N} \]

这里的 M、N、K 描述矩阵运算的逻辑维度。真正执行时，硬件会把矩阵分解成适合其计算单元的 Tile 或 Fragment。

### 5.1 NVIDIA Tensor Core：SM 内的矩阵执行单元

NVIDIA Tensor Core 是 SM 内的专用矩阵计算单元。它执行 MMA（Matrix Multiply-Accumulate）操作，输入可以是多种低精度或高精度数据类型，累加结果则由相应的 accumulator 类型保存。

在 Hopper 中，程序可以通过不同层级的 MMA 指令使用 Tensor Core：

- **Warp-level MMA：** 由一个 Warp 协作完成矩阵操作，操作数以分布式 Fragment 的形式组织。
- **Warpgroup MMA（WGMMA）：** Hopper 引入的 Warpgroup 级矩阵操作，由多个 Warp 协作，具有异步执行语义。

这里有两个容易混淆的层次：

1. Tensor Core 是硬件计算单元。
2. MMA / WGMMA 是软件可见的矩阵指令接口，用来请求硬件执行相应的矩阵操作。

指令的 M/N/K 形状、输入数据类型、Accumulator 类型、Warp 或 Warpgroup 的参与方式，都会影响操作数在 Register / Shared Memory 中的组织方式。具体的指令形状和 Layout 属于第五章 ISA / Compiler 的深入内容。

![NVIDIA 官方：A100 与 H100 Tensor Core 结构和吞吐对比（Hopper Figure 5）](https://developer-blogs.nvidia.com/wp-content/uploads/2022/03/A100-FP16-vs-H100-FP16-625x346.png)

<small>图 1-3：NVIDIA 官方对 A100 与 H100 FP16 Tensor Core 结构和吞吐的示意对比。它说明 Tensor Core 代际演进会改变每个单元的计算能力；图中的 3× 是该图所对应的 FP16 比较，不应泛化为所有数据类型和所有工作负载。来源：[NVIDIA Hopper Architecture In-Depth, Figure 5](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。</small>

### 5.2 AMD Matrix Core：通过 Wavefront-level MFMA 指令执行矩阵运算

AMD CDNA 的矩阵计算主要通过 MFMA（Matrix Fused Multiply-Add）等指令暴露给软件。

MFMA 不是普通的 VALU 指令逐元素执行一串 FMA。它是一条矩阵语义的 Wavefront-level 指令：

- Wavefront 中多个 Lane 按规定的 Register Layout 持有矩阵 Fragment。
- 指令描述一个矩阵乘加操作及其形状、数据类型。
- Matrix execution resources 完成矩阵乘加。
- 结果按规定分布到 accumulator registers；在 CDNA 中，矩阵累加通常会涉及 AGPR（Accumulator VGPR）等专用寄存器资源。

AMD CDNA4 ISA Reference Guide 的 Chapter 7 专门描述 MFMA，包括输入/输出 Layout、不同数据类型、Block Scaled Matrix 和依赖要求。尤其值得看的是 Section 7.1.1：它用 Lane 和 Register 两个维度描述矩阵 Fragment 的分布。

**官方资料：** [AMD CDNA4 ISA — Chapter 7: Matrix Arithmetic Instructions](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=50)。

对 AMD 来说，理解 Matrix Core 不能只看 CU 里有多少矩阵运算资源，还必须理解一个 Wavefront 的 Lane 如何持有 A、B 和 C 的 Fragment，以及 MFMA 指令执行后结果如何落到 accumulator。

### 5.3 Google MXU：Systolic Array 中的数据流就是计算组织

Google TPU 的 MXU 使用 Systolic Array。它与 GPU Tensor Core / MFMA 最大的区别，不只是计算指令形状不同，而是矩阵计算的主要数据流组织方式不同。

在典型 Systolic Array 中，Processing Elements（PE）排列成二维阵列。A、B 操作数按照预定方向在 PE 之间传播；每个 PE 执行乘加，并保留或更新局部累加结果。

![Google 官方：第一代 TPU Systolic Array 数据流示意](https://storage.googleapis.com/gweb-cloudblog-publish/images/tpu-17u39j.max-500x500.PNG)

<small>图 1-4：Google 对第一代 TPU Systolic Array 的官方示意，用于解释输入与权重如何流经阵列。它是 TPU v1 的概念图，不是 Ironwood 的物理布局。来源：[An in-depth look at Google’s first TPU](https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu)。</small>

Google 当前公开架构资料给出的 MXU 阵列规模会随代际变化：TPU v6e 和 TPU7x 使用 256×256 的 Systolic Array；更早代际主要是 128×128。这个数字描述 MXU 的矩阵计算阵列，不意味着 Pallas 的 BlockSpec 必须设置成同样大小。

这里要抓住 Systolic Array 的核心：数据沿着阵列规律移动，PE 在数据经过时反复使用它们。阵列可以获得很高的矩阵吞吐，但也更依赖合适的 Tile、数据到达顺序和阵列利用率。

### 5.4 三种 Matrix Engine 不能直接画等号

| 维度 | NVIDIA Tensor Core | AMD Matrix Core / MFMA | Google MXU |
|---|---|---|---|
| 所属层级 | SM 内的矩阵执行单元 | CU 内的矩阵执行资源 | TPU TensorCore 内的 Matrix Multiply Unit |
| 软件接口 | MMA / WGMMA 等指令 | MFMA / WMMA 等指令 | Pallas / Mosaic 等编译器抽象 |
| 并行组织 | Warp / Warpgroup 协作 | Wavefront-level Matrix Instruction | Systolic Array 数据流 |
| 操作数组织 | Register / Shared Memory Fragment | Lane / VGPR / AGPR Fragment | VMEM / VREG 与 MXU 原生 Tile |
| 关键约束 | 指令形状、Fragment Layout、Warpgroup 协作 | Lane-to-Fragment Mapping、MFMA 依赖、Accumulator | Block Mapping、MXU Tile、阵列数据流和 Compiler Schedule |

这张表是功能与软件接口层面的对照，不代表三者处于完全相同的物理层级。尤其 Google TensorCore 是一个包含 MXU、VPU、Scalar Unit 等资源的计算子系统，而 NVIDIA Tensor Core 是 SM 内的矩阵执行单元。

---

## 6. 用同一个 GEMM 看三家如何映射计算

现在把抽象概念放到同一个工作负载中：

\[ C_{M\times N} = A_{M\times K}B_{K\times N} \]

为了提高复用，程序不会把整个矩阵一次性交给计算单元，而是将 M、N、K 维度分成 Tile。

### 6.1 NVIDIA 的映射路径

```text
CUDA Grid
  ↓
CTA / Thread Block
  ↓
SM residency
  ↓
Threads grouped into Warps
  ↓
Warp-level MMA or Warpgroup WGMMA
  ↓
Tensor Core execution
  ↓
Accumulator / output tile
```

CTA 决定一个逻辑工作块的执行范围；Warp / Warpgroup 决定哪些线程协作执行矩阵操作；MMA 指令决定硬件矩阵单元执行什么形状的运算。

这里的 CTA Tile、Shared Memory Tile、Register Fragment 和 MMA Native Shape 不是同一个概念。它们分别处于 Kernel 分块、片上存储、线程寄存器布局和硬件矩阵指令等不同层级。

### 6.2 AMD 的映射路径

```text
Dispatch Grid
  ↓
Workgroup assigned to a CU
  ↓
Workgroup contains Wavefronts
  ↓
Each Wavefront owns distributed matrix fragments
  ↓
MFMA instruction
  ↓
Matrix execution resources
  ↓
Accumulator registers / output tile
```

AMD 的关键是理解 Wavefront 内的 Lane / Register Layout：一个逻辑矩阵 Tile 如何分布到多个 Work-item 的 VGPR / AGPR 中，以及 MFMA 指令如何把这些分布式 Fragment 解释成矩阵操作数。

### 6.3 Google TPU 的映射路径

```text
Pallas Grid / Program
  ↓
BlockSpec selects a logical block
  ↓
Compiler assigns physical layout and pipeline
  ↓
Tile is staged in VMEM / VREG
  ↓
Compiler lowers work to MXU-native operations
  ↓
Systolic Array performs matrix multiplication
  ↓
Results return to vector/register or memory spaces
```

这里要区分三层 Tile：

1. **Logical Block：** Pallas 的 Grid / BlockSpec 决定一个 Program 处理哪块逻辑数据。
2. **Physical Layout：** Compiler 决定数据如何表示在 VMEM / VREG 等硬件可见资源中。
3. **MXU Native Tile：** Matrix Engine 实际执行的原生矩阵操作形状。

因此，Pallas 的 BlockSpec shape 不等于 MXU 的原生矩阵指令形状。较大的 Pallas Block 可以由 Compiler 继续拆成多个 MXU 操作。

### 6.4 同一个 GEMM 的伪代码

下面只表达算法与计算 Tile 的关系，不代表任何一家厂商的真实 API：

```text
for each output tile (m0, n0):
    acc = initialize_accumulator()

    for k0 in range(0, K, BK):
        A_tile = get_A_tile(m0, k0)
        B_tile = get_B_tile(k0, n0)
        acc = matrix_multiply_accumulate(A_tile, B_tile, acc)

    write_output_tile(acc, m0, n0)
```

三家真正不同的是：`get_A_tile / get_B_tile` 如何映射到存储和寄存器、矩阵操作如何映射到各自的 Matrix Engine，以及谁负责调度和同步。数据搬运和 Pipeline 的具体实现放在第三章。

---

## 7. 为什么峰值算力不等于实际吞吐？

现在可以把前面所有概念串起来。一个矩阵单元即使峰值吞吐很高，也必须同时满足几个条件：

1. 有足够多的独立计算工作。
2. 调度器或编译器能够及时提供可执行指令。
3. 操作数以正确的数据类型和 Layout 到达矩阵单元。
4. Tile 形状能够充分利用矩阵阵列。
5. 累加和结果写回不会让执行流水线频繁等待。

### 7.1 Occupancy、TLP、ILP 不是一回事

- **Occupancy：** 当前驻留的 Warp / Wavefront 数量相对于硬件可驻留上限的比例。它反映并发容量。
- **TLP（Thread-Level Parallelism）：** 通过同时保留多个 Warp / Wavefront，在某个执行组等待时切换到其他可执行工作。
- **ILP（Instruction-Level Parallelism）：** 在同一个执行流中暴露多个互相独立的指令，让不同操作有机会重叠执行。

高 Occupancy 不保证高利用率，因为 Resident Warp 可能都在等待依赖；低 Occupancy 也不一定差，因为单个 Warp 内可能有足够 ILP，或者 Kernel 本身没有长延迟等待。

对 NVIDIA 来说，可以在 Nsight Compute 中观察 Active Warps、Eligible Warps、Issued Warps 和 Scheduler Issue Slots。对 AMD，可以通过 ROCm Compute Profiler 分析 Wavefront、SIMD 和各执行管线的活动情况。TPU 则需要结合 Pallas / XLA 的编译结果、执行模型和可用的性能工具分析，不能照搬 GPU 的 Warp 指标。

### 7.2 Matrix Engine 的利用率为什么会下降？

**Tile 太小或形状不匹配。** 如果逻辑矩阵 Tile 不能充分覆盖矩阵单元的原生计算形状，可能出现 Padding、无效计算或阵列空闲。

**K 维度太短。** 矩阵计算可能很快完成，但启动、装载、累加和收尾成本无法被足够多的计算摊薄。

**操作数布局不合适。** 即使 Matrix Engine 有空闲周期，如果 A/B Fragment 没有以它要求的 Layout 准备好，计算也无法持续推进。

**依赖链过长。** 连续矩阵操作之间如果存在无法隐藏的累加或同步依赖，可能限制后续指令发射。

**阵列 Fill / Drain 成本。** 对 Systolic Array 来说，数据进入阵列和离开阵列需要时间。小矩阵或短 K 维度的任务，可能还没进入稳定的满载阶段就已经结束。

**非矩阵操作占比过高。** Attention 中的 Softmax / Reduction，MoE 中的 Routing / Dispatch，都可能让 Matrix Engine 以外的资源成为瓶颈。

### 7.3 峰值 FLOPS 的口径也需要小心

矩阵计算的理论峰值通常与每周期可执行的 MAC 数、时钟频率和并行计算单元数量有关。很多规格表按约定把一次乘法和一次加法计作 2 FLOPs，因此一个 MAC 通常按 2 FLOPs 计。

但比较峰值时必须确认：

- 数据类型是 FP64、FP32、TF32、BF16、FP16、FP8 还是更低精度？
- 是否使用 Structured Sparsity 或其他稀疏加速条件？
- 数字是单个 Compute Unit、单个 Chip 还是整块 Accelerator？
- 是否使用 Boost Clock 或特定功耗配置？
- 一个厂商的 Matrix Engine 峰值是否与另一个厂商的 Vector / Matrix 混合峰值采用相同统计口径？

如果这些条件没有对齐，直接比较两个 TFLOPS 数字没有意义。

---

## 8. 三种架构背后的设计取舍

| 设计维度 | NVIDIA GPU | AMD CDNA | Google TPU |
|---|---|---|---|
| 通用并行抽象 | Thread / Warp / CTA | Work-item / Wavefront / Workgroup | Program / Tile，由 Compiler 映射 |
| 计算组织 | 通用 SM 管线 + Tensor Core | CU 内 Scalar / Vector / Matrix 管线 | TensorCore 子系统中的 MXU / VPU / Scalar Unit |
| 主要调度思路 | 硬件 Warp Scheduler 管理驻留 Warps | 硬件 Wavefront Scheduler 管理 Wavefronts | Compiler 组织程序和异步执行单元 |
| 矩阵计算方式 | MMA / WGMMA 映射到 Tensor Core | MFMA / WMMA 映射到 Matrix Core | MXU Systolic Array |
| 主要优势 | 编程灵活、通用执行与专用矩阵硬件结合 | SIMD / Wavefront 执行模型与矩阵指令结合，ISA 和软件栈公开度较高 | 矩阵阵列和编译器协同设计，针对规则张量计算高度专用化 |
| 主要约束 | Warp、Register、Shared Memory、MMA Fragment 和 Pipeline 需要协调 | Wavefront、VGPR / AGPR、LDS、MFMA Layout 需要协调 | Tile / Layout / VMEM / MXU 原生形状必须由 Compiler 协调 |

这不是简单的优劣排名，而是三种不同的设计选择：

- NVIDIA 更强调通用 GPU 执行模型与专用 Matrix Engine 的结合。
- AMD 保留 Wavefront / SIMD 执行基础，同时在 CU 中提供专用 Matrix 指令和执行资源。
- Google 更强调面向 AI 的专用矩阵阵列，并把更多工作映射与异步协调责任交给 Compiler。

哪一种更好，取决于 Workload、软件栈、系统规模、功耗和成本目标，而不是只看 Matrix Engine 的峰值算力。

---

## 本章总结

本章最重要的不是记住三家分别叫什么，而是建立下面这条因果链：

```text
Workload 的计算形态
        ↓
硬件选择通用执行资源还是专用计算单元
        ↓
编程模型把并行工作组织成 Thread / Warp / Wavefront / Tile
        ↓
Scheduler 或 Compiler 安排执行顺序
        ↓
Matrix / Vector / Scalar Pipeline 执行具体操作
        ↓
数据供给、依赖和资源限制决定实际吞吐
```

需要牢牢记住的边界：

1. Warp、Wavefront、MXU 不在同一个层级，不能一一对应。
2. NVIDIA Tensor Core 是 SM 内的矩阵执行单元；Google TensorCore 是更大的计算子系统。
3. AMD Wavefront 是 64 个 Work-item 的执行组；CDNA4 CU 具有多条 SIMD / SALU / Matrix 执行资源。
4. Occupancy 描述驻留并发容量，不直接代表执行单元利用率。
5. Matrix Engine 的峰值吞吐必须结合 Operand Layout、数据供给、Tile 形状和调度方式理解。

下一章进入 Memory Architecture：这些执行单元所需的操作数分别存在哪里？Register、LDS / Shared Memory、Cache 和 HBM 如何共同决定数据能否及时到达计算单元？

## 参考资料与原始架构图

### NVIDIA

1. [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)：H100 / GH100 的 SM、Tensor Core、Warp、Thread Block Cluster 与架构代际信息。重点看 Figure 4（SM）和 Figure 5（Tensor Core）。
2. [NVIDIA Nsight Compute Profiling Guide — Streaming Multiprocessor](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：SM Subpartition、Warp Scheduler、Eligible Warp、Issued Warp 和执行资源。
3. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)：Thread、Warp、CTA、SIMT 和执行模型。

### AMD

4. [AMD CDNA4 Instruction Set Architecture](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)：Wavefront、SALU / VALU、EXEC、MFMA、矩阵 Fragment Layout。重点看 Chapter 4、5、6、7。
5. [AMD ROCm Compute Profiler — Compute Unit](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.1/conceptual/cdna/compute-unit.html)：CU 的执行管线和资源组织。
6. [AMD ROCm Compute Profiler — Pipeline Descriptions](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.1/conceptual/cdna/pipeline-descriptions.html)：VALU、SALU、Scheduler 和不同指令类别的执行路径。

### Google TPU

7. [Google Cloud TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)：TensorCore、MXU、VPU、Scalar Unit，以及不同 TPU 代际的 MXU 规模。
8. [JAX Pallas TPU — Hardware Details](https://docs.jax.dev/en/latest/pallas/tpu/details.html)：TPU 的程序执行模型、异步 Compute Unit 和 Memory Space。
9. [JAX Scaling Book — How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)：TensorCore 的教学抽象图和 TPU 计算模型。
10. [Google Cloud — An in-depth look at Google’s first TPU](https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu)：第一代 TPU 的 Systolic Array 原始图与设计背景。

## 自测问题

1. 为什么 Scalar / Vector / Matrix 是计算形态，而不一定是三块独立硬件？
2. SIMD 与 SIMT 分别描述什么？为什么 Wavefront 不是与 SIMD 并列的计算原理？
3. NVIDIA Warp、AMD CDNA4 Wavefront 和 Google MXU 分别处于什么抽象层级？
4. H100 SM 中 Warp Scheduler、Register File、Tensor Core 和 Shared Memory 分别承担什么职责？
5. AMD CU 中 SALU、VALU、VGPR、SGPR、EXEC 和 MFMA 如何协作？
6. 为什么 Google TensorCore 不能与 NVIDIA Tensor Core 画等号？
7. NVIDIA 的 Eligible Warp 与 Active Warp 有什么区别？
8. Occupancy 高为什么仍然可能没有足够的 Eligible Warps？
9. 同一个 GEMM Tile 在 NVIDIA、AMD、Google TPU 上分别经过哪些执行层级？
10. 为什么一个 MXU / Tensor Core 的峰值 FLOPS 很高，实际 GEMM 仍可能跑不满？
