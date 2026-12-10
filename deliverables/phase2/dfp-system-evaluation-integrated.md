# 新型存算架构在 LLaMA3-70B 与 DeepSeek-R1 上的系统性评估

第二阶段交付件三 · 整合版

本报告评估 CIM-TSP 在语言模型推理中的执行时延和单片动态能耗。四种架构统一采用 12 nm、1 GHz 和 INT8 矩阵运算。正文以 **64 片 Ascend 910、64 片 TPU v4** 为主流架构对照，附录给出两者各 **8 片**时的结果。原生 TSP 与 CIM-TSP 采用相同的片数、层分配和互连，用这组配对结果评估 CIM 替换矩阵计算通路对时延的影响。

在 batch = 1 的两个代表点，CIM-TSP 相对同片数原生 TSP 的时延分别降低 **4.43%**（LLaMA 整模单步 Decode，KV = 4096）和 **3.25%**（DeepSeek 连续四层，KV = 131072）。扩大到完整扫描范围后，优势随批量和上下文长度变化。对 Ascend 和 TPU，部署规模也会影响比较结论，尤其是两者在 DeepSeek 长上下文代表点的时延排序。[主对照逐点数据](figures/figure-data.json) · [8 片对照逐点数据](figures-8chip/figure-data.json)

## 表 1　四种架构的单芯片规格

| 架构 | INT8 峰值（TOPS） | 主要存储 | 存储带宽 | 单向互连（GB/s） |
| --- | ---: | --- | --- | --- |
| Ascend 910 | 524 | 32 GB HBM | HBM 1.2 TB/s | HCCS 30 · PCIe 32 · RoCE 12.5 |
| TPU v4 | 262 | 32 GiB HBM | HBM 1.2 TB/s | ICI 50 |
| TSP | 819 | 220 MiB MEM | MEM 56.32 TB/s | Dragonfly 各类链路 12.5 |
| CIM-TSP | 819 | 220 MiB MEM + 12.5 MiB 权重 SRAM | MEM 56.32 TB/s | Dragonfly 各类链路 12.5 |

INT8 峰值按 1 MAC = 2 ops 折算并取整。MEM 带宽取独立读、写通路之和，HBM 取参考配置的接口带宽。CIM-TSP 的权重 SRAM 用于存放阵列当前使用的权重块。

## 表 2　两种模型的多片部署配置

| 架构 | LLaMA3-70B · 80 层 | DeepSeek-R1 · 第 30–33 层 | 部署组织 |
| --- | --- | --- | --- |
| Ascend 910 | 64 片 = PP1 × TP64 | 64 片 = PP1 × TP64 = PP1 × EP16 × ETP4 | 8 台八片服务器，1 个 RoCE 叶节点 |
| TPU v4 | 64 片 = PP1 × TP64 | 64 片 = PP1 × TP64 = PP1 × EP16 × ETP4 | 4 × 4 × 4 ICI 电气域 |
| TSP | 320 片 = PP80 × TP4 | 256 片 = PP4 ×（TP8 + EP7 × ETP8） | LLaMA 5 架，DeepSeek 4 架 |
| CIM-TSP | 320 片 = PP80 × TP4 | 256 片 = PP4 ×（TP8 + EP7 × ETP8） | LLaMA 5 架，DeepSeek 4 架 |

PP 为流水级数，TP 为张量并行片数，EP 为专家组数，ETP 为每个专家的分片数。DeepSeek 的 TP 指注意力分片。Ascend 和 TPU 在同一批芯片上执行注意力与专家计算。两种 TSP 每级分配 8 片执行注意力、56 片执行专家计算，后者组成 7 个八片组。

**8 片对照**沿用单流水级和每个专家 4 片的设定。Ascend 和 TPU 的 LLaMA 均为 **8 片 = PP1 × TP8**，DeepSeek 均为 **8 片 = PP1 × TP8 = PP1 × EP2 × ETP4**。Ascend 使用一台八片服务器，两个四片 HCCS 组之间经 PCIe 互连。TPU 使用 2 × 2 × 2 ICI 网格。跨架构时延按表列出的整个部署计算。

**工作负载与统计方法。** LLaMA 整模 Decode 覆盖全部 80 个 Decoder 层，省略词嵌入、末端归一化和词表投影。DeepSeek 执行第 30–33 层（从 0 编号），以下时延均对应这四层。每点取连续两次执行的平均时延，DeepSeek 再对 16 条专家路由轨迹等权平均。各架构和两种部署规模使用相同的配对轨迹。

## 图 3　不同批量与上下文长度下的执行时延

![四种架构在不同 batch 与初始 KV 长度下的时延，Ascend 和 TPU 各 64 片](figures/03-decode-latency.png)

batch 取 1、2、4、8。LLaMA 的初始 KV 长度取 512、1024、2048、4096 token，DeepSeek 取 2048、8192、32768、131072 token。两幅子图均采用以 10 为底的对数纵轴，柱顶对应实际时延（ms）。128 个工作点中有 118 个取得时延，横轴下方的 × 标出 10 个容量超限点。两种 TSP 的超限组合相同，分别为 LLaMA 的 batch 8、KV 4096，以及 DeepSeek 的 batch 2/4/8、KV 131072 和 batch 8、KV 32768。

**LLaMA。** 两种 TSP 均能运行的 15 个工作点中，CIM-TSP 有 7 个点时延更低，包括 batch = 1 的全部四档 KV。CIM-TSP 的模型权重存放在片上 MEM，每次矩阵运算从空的阵列权重槽开始。四个槽在本次运算内轮换复用，每个 Decode 步重新装载 FFN gate 权重。

**DeepSeek。** 在 batch = 1 时，随 KV 从 2048 增至 131072，CIM-TSP 与 TSP 的四层时延差（前者减后者）依次为 **+6.80、+4.38、−0.70、−23.71 µs**。两个短上下文点由原生 TSP 领先，32768 token 时两者相差不足 1 µs，131072 token 时 CIM-TSP 的领先幅度扩大。[图 3 逐点数据与容量记录](figures/figure-data.json)

## 图 4　四种架构执行代表性 FFN 的单片动态能耗

![LLaMA3-8B 单层 FFN 和 DeepSeek-R1 单专家 FFN 每次调用的单片动态能耗](figures/04-ffn-energy.png)

左图执行 LLaMA3-8B 单层 FFN，隐藏维为 4096，中间维为 14336。右图执行 DeepSeek-R1 的一个专家 FFN，隐藏维为 7168，中间维为 2048。横轴分别表示一次送入该层和一次送达该专家的 token 数。纵轴表示单片完成整批 SwiGLU FFN 调用的动态总能量（mJ），包括 gate、up、激活和 down 投影。每项都在一片芯片上运行，两种集群规模共用这组结果。

一次送入 8 个 token 时，LLaMA3-8B FFN 在原生 TSP 和 CIM-TSP 上分别消耗 **0.410 和 0.241 mJ**，DeepSeek 单专家 FFN 分别消耗 **0.102 和 0.060 mJ**。数字 MAC 采用 0.209232 pJ/MAC，CIM 阵列采用 0.086423 pJ/MAC。模型按动作累计动态能量，含片内存储、权重流传输及其他已建模活动，静态与漏电功耗未计入。[动作计费映射](../../configs/energy/action_mapping.json) · [能耗模型说明](https://github.com/pku-pacific-lab-team/huawei_dfp/pull/13)

单片 CIM-TSP 执行 LLaMA3-8B 单层 FFN 的四个工作点如下。8-token 行给出表 6 所用的整片动态能效。

| 送入 FFN 的 token 数 | 执行时间（µs） | 有效算力（TOPS） | 平均动态功耗（W） | 动态能效（TOPS/W） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.621 | 30.32 | 8.49 | 3.572 |
| 8 | 14.444 | 195.14 | 16.72 | 11.672 |
| 32 | 24.616 | 458.01 | 29.71 | 15.418 |
| 64 | 46.174 | 488.34 | 29.98 | 16.290 |

## 图 5　代表性工作点的系统时延分解

![batch 为 1 的四架构关键路径时延分解，Ascend 和 TPU 各 64 片](figures/05-latency-breakdown.png)

图中沿系统关键路径累计 Attention、FFN / MoE、其余算子和片间通信的耗时。每个算子包含计算、未隐藏的搬运等待和自身的流水控制。片间通信包含 TP 归约、PP 传输、专家分派与返回、结果广播，以及通信占用共享端口引起的等待。每段时间只计一次。

LLaMA 在 batch = 1、KV = 4096 时，320 片 TSP 和 CIM-TSP 的单步 Decode 时延分别为 **3.931 和 3.757 ms**。DeepSeek 在 batch = 1、KV = 131072 时，256 片 TSP 和 CIM-TSP 的四层时延分别为 **0.731 和 0.707 ms**。两个代表点上，片间通信分别占 CIM-TSP 关键路径的 **60.2% 和 50.0%**。在 LLaMA 代表点，仅 TP 归约就占 1.528 ms，是耗时最长的片间通信项。[图 5 时延分项](figures/figure-data.json)

### 同一代表点的 8 片与 64 片对照

| 工作负载（batch = 1） | 架构 | 8 片时延（ms） | 64 片时延（ms） | 时延降幅 |
| --- | --- | ---: | ---: | ---: |
| LLaMA 整模单步 Decode · KV 4096 | Ascend 910 | 19.306 | 10.641 | 44.9% |
| LLaMA 整模单步 Decode · KV 4096 | TPU v4 | 17.711 | 8.287 | 53.2% |
| DeepSeek 连续四层 · KV 131072 | Ascend 910 | 3.247 | 2.371 | 27.0% |
| DeepSeek 连续四层 · KV 131072 | TPU v4 | 3.805 | 2.266 | 40.4% |

以 8 片时延为基准，降幅按两组未舍入的仿真值计算。两个模型合计，Ascend 和 TPU 各有 32 个可配对的扫描点，64 片部署在各自全部 32 个点上时延均较低。在 DeepSeek 长上下文代表点，8 片时 Ascend 更快，64 片时 TPU 更快。随片数变化的还有注意力 TP 宽度、专家组数及互连拓扑，表中降幅反映这些部署变化的合计效果。[8 片逐点结果](figures-8chip/figure-data.json) · [64 片逐点结果](figures/figure-data.json)

## 表 6　SOW 验收指标对照

| 评估对象 | 工艺 | 频率 | INT8 峰值（TOPS） | AE（TOPS/mm²） | EE（TOPS/W） |
| --- | --- | --- | ---: | ---: | ---: |
| CIM Cluster（单核） | 12 nm | 1 GHz | 51.2 | 13.0（Macro 折算） | 23.14 |
| CIM-TSP（16 核 Die） | 12 nm | 1 GHz | 819 | 13.0（Macro 折算） | 11.672 |

<!-- macro-ae:start -->
本阶段按 Macro 层级评估 AE。12 nm 文献实测值为 41.6 TOPS/mm²（4 位输入、4 位权重）。按位宽乘积折算，INT8 在 800 MHz 下为 10.4 TOPS/mm²。假设面积和每周期吞吐不变，外推至 1 GHz 为 13.0 TOPS/mm²。 [Lee 等（2022）](https://doi.org/10.1109/VLSITechnologyandCir46769.2022.9830438)　[对照表 I](https://patents.google.com/patent/US12482520B2/en#description)

单核 AE 目标为 > 2 TOPS/mm²。两行均按 Macro 口径折算。汇总 16 核时，阵列峰值算力和 Macro 面积均增加至 16 倍，面效仍为 13.0 TOPS/mm²。完整芯片的物理面效还须计入共享存储、外围逻辑与互连面积。
<!-- macro-ae:end -->

一个独立 Cluster 任务域对应一核。单核 EE 目标为 > 20 TOPS/W，表中 **23.14 TOPS/W** 按 2 ops/MAC 和 0.086423 pJ/MAC 折算，覆盖阵列 MAC 动态能量。

16 核 Die 的输出算力目标为 128 TOPS，能效目标为 > 2 TOPS/W。表中 **819 TOPS** 为与表 1 一致的 INT8 理论峰值。图 4 的 8-token 单片 FFN 仿真给出的有效算力为 **195.14 TOPS**，平均动态功耗为 **16.72 W**，对应整片有效动态能效 **11.672 TOPS/W**。[单片指标计算](../../src/models/single_chip_energy.py) · [CIM 能耗系数](../../configs/energy/profiles/cim_tsp.json)

## 附录 A　Ascend 与 TPU 各 8 片的完整结果

### A.1　不同批量与上下文长度下的执行时延

![8 片对照的完整扫描，横轴为初始 KV 长度，纵轴为对数时延](figures-8chip/03-decode-latency.png)

子图、扫描点和纵轴刻度与正文图 3 对齐。Ascend 与 TPU 各自的 32 个扫描点均通过 8 片部署的容量检查。TSP 与 CIM-TSP 使用表 2 的片数及原有配对结果。

### A.2　代表性工作点的系统时延分解

![8 片对照的代表点时延分解，对应正文图 5](figures-8chip/05-latency-breakdown.png)

左图为 LLaMA 整模单步 Decode（KV = 4096），右图为 DeepSeek 连续四层（KV = 131072），batch 均为 1。柱顶给出每种部署的总时延，分项沿用正文图 5 的关键路径口径。

**逐点数据与复现。** [64 片数据](figures/figure-data.json) · [64 片绘图复现命令](figures/README.md#复现) · [8 片数据](figures-8chip/figure-data.json) · [8 片绘图复现命令](figures-8chip/README.md#复现)
