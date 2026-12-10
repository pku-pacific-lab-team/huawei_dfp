# 第二阶段交付件三 · 系统评估图表（Ascend、TPU 各 8 片）

四种架构统一到 12 nm、1 GHz，矩阵计算采用 INT8。系统时延由多片部署仿真给出，FFN 能耗采用单片动态口径。

## 表 1　四种架构的单芯片规格

| 架构 | INT8 峰值（TOPS） | 主要存储 | 存储带宽 | 单向互连（GB/s） |
| --- | --- | --- | --- | --- |
| Ascend 910 | 524 | 32 GB HBM | HBM 1.2 TB/s | HCCS 30 · PCIE 32 · ROCE 12.5 |
| TPU v4 | 262 | 32 GiB HBM | HBM 1.2 TB/s | ICI 50 |
| TSP | 819 | 220 MiB MEM | MEM 56.32 TB/s | Dragonfly 各类链路 12.5 |
| CIM-TSP | 819 | 220 MiB MEM + 12.5 MiB 权重 SRAM | MEM 56.32 TB/s | Dragonfly 各类链路 12.5 |

INT8 峰值按 1 MAC = 2 ops 折算并取整。MEM 带宽取独立读、写通路的合计。HBM 使用参考配置的接口带宽。CIM-TSP 的权重 SRAM 专供阵列驻留权重。

## 表 2　两种模型的多片部署配置

| 架构 | LLaMA3-70B · 80 层 | DeepSeek-R1 · 第 30–33 层 | 部署组织 |
| --- | --- | --- | --- |
| Ascend 910 | 8 片 = PP1 × TP8 | 8 片 = PP1 × TP8 = PP1 × EP2 × ETP4 | 1 台八片服务器（2 个四片 HCCS 组，组间经 PCIe） |
| TPU v4 | 8 片 = PP1 × TP8 | 8 片 = PP1 × TP8 = PP1 × EP2 × ETP4 | 2 × 2 × 2 ICI 网格 |
| TSP | 320 片 = PP80 × TP4 | 256 片 = PP4 ×（TP8 + EP7 × ETP8） | LLaMA 5 架，DeepSeek 4 架 |
| CIM-TSP | 320 片 = PP80 × TP4 | 256 片 = PP4 ×（TP8 + EP7 × ETP8） | LLaMA 5 架，DeepSeek 4 架 |

PP 表示流水级数，TP 表示张量并行片数（DeepSeek 中为注意力片数），EP 表示专家组数，ETP 表示每组片数。Ascend 和 TPU 的注意力与专家复用同一批 8 片。两种 TSP 每级分别为注意力和专家配片，括号内的加号表示两者片数相加。LLaMA 整模 Decode 覆盖全部 80 个 Decoder 层，省略词嵌入、末端归一化和词表投影。

## 图 3　不同批量与上下文长度下的执行时延

![不同批量与上下文长度下的执行时延](03-decode-latency.png)

两个模型的 batch 均取 1、2、4、8。LLaMA 的初始 KV 长度取 512、1024、2048、4096 token，DeepSeek 取 2048、8192、32768、131072 token。纵轴采用以 10 为底的对数刻度，柱顶对应实际时延（ms）。128 个工作点中，118 个得到时延，10 个超出固定部署容量，在横轴下方以 × 标出。

CIM-TSP 执行 LLaMA 时，模型权重存放在片上 MEM。每次矩阵运算从空的阵列权重槽开始，四个槽在该次运算内轮换和复用。每个 Decode 步都从 MEM 重新装载 FFN gate 权重。两种 TSP 均能运行的 15 个 LLaMA 工作点中，CIM-TSP 有 7 个工作点时延更低。

DeepSeek 在 batch = 1 时，按 KV 从短到长排列，CIM-TSP 相对 TSP 的四层时延差（CIM-TSP 减 TSP）依次为 +6.80、+4.38、-0.70、-23.71 µs。在图 5 的 KV = 131072 代表点，TSP 和 CIM-TSP 分别为 0.731 和 0.707 ms。

Ascend 910 与 TPU v4 各使用 8 片，两者合计 64 个扫描点，其中 64 个通过容量检查并取得时延。

## 图 4　四种架构执行代表性 FFN 的单片动态能耗

![四种架构执行代表性 FFN 的单片动态能耗](04-ffn-energy.png)

LLaMA3-8B 单层 FFN 的隐藏维和中间维分别为 4096、14336，DeepSeek-R1 单专家为 7168、2048。横轴分别表示一次送入该 FFN 和一次送达该专家的 token 数。纵轴为一次 SwiGLU FFN 调用处理这批输入的动态总能量（mJ），包含 gate、up、激活和 down 投影。柱顶数字给出整批调用的实际总值。

Ascend、TPU 和原生 TSP 的数字 MAC 按 0.209232 pJ/MAC 计费，约合 9.56 TOPS/W。CIM 阵列的 MAC 动作从 7 nm 参考按 √(12/7) 缩放至 0.086423 pJ/MAC，约合 23.14 TOPS/W。Ascend 和 TPU 的计费 MAC 数剔除 M 维填充，CIM-TSP 计入权重流传输。FFN 动态能量汇总各类已建模动作，静态与漏电功耗未计入。[PR #13](https://github.com/pku-pacific-lab-team/huawei_dfp/pull/13) · [动作计费映射](../../../configs/energy/action_mapping.json)

单片 CIM-TSP 执行 LLaMA3-8B FFN 的四档输入规模如下，其中 8-token 工作点用于表 6 的整片动态能效。

| 送入 FFN 的 token 数 | 执行时间（μs） | 有效算力（TOPS） | 平均动态功耗（W） | 动态能效（TOPS/W） |
| --- | --- | --- | --- | --- |
| 1 | 11.621 | 30.32 | 8.49 | 3.572 |
| 8 | 14.444 | 195.14 | 16.72 | 11.672 |
| 32 | 24.616 | 458.01 | 29.71 | 15.418 |
| 64 | 46.174 | 488.34 | 29.98 | 16.290 |

## 图 5　代表性工作点的系统时延分解

![代表性工作点的系统时延分解](05-latency-breakdown.png)

LLaMA 在 batch = 1、初始 KV = 4096 时，TSP 和 CIM-TSP 的整模单步 Decode 时延分别为 3.931 和 3.757 ms。DeepSeek 统计连续四层执行一次。图中按关键路径分为 Attention、FFN / MoE、其余算子和片间通信。每个算子计入自身的计算、未隐藏的搬运等待和片内流水控制时间。例如，QK 的流水填充计入 Attention，FFN 投影的权重切换计入 FFN / MoE，归一化和残差的耗时计入其余算子。片间通信包含 TP 归约、PP 传输、专家分派与返回、结果广播，以及通信占用共享端口导致本地算子延迟启动的等待。每段关键路径时间只计一次。

在上述代表点，8 片 Ascend 910 和 8 片 TPU v4 的 LLaMA 整模单步 Decode 时延分别为 19.306 和 17.711 ms，DeepSeek 连续四层执行时延分别为 3.247 和 3.805 ms。

## 表 6　SOW 验收指标对照

| 评估对象 | 工艺 | 频率 | INT8 峰值（TOPS） | AE（TOPS/mm²） | EE（TOPS/W） |
| --- | --- | --- | --- | --- | --- |
| CIM Cluster（单核） | 12 nm | 1 GHz | 51.2 | 13.0（Macro 折算） | 23.14 |
| CIM-TSP（16 核 Die） | 12 nm | 1 GHz | 819 | 13.0（Macro 折算） | 11.672 |

<!-- macro-ae:start -->
本阶段按 Macro 层级评估 AE。12 nm 文献实测值为 41.6 TOPS/mm²（4 位输入、4 位权重）。按位宽乘积折算，INT8 在 800 MHz 下为 10.4 TOPS/mm²。假设面积和每周期吞吐不变，外推至 1 GHz 为 13.0 TOPS/mm²。 [Lee 等（2022）](https://doi.org/10.1109/VLSITechnologyandCir46769.2022.9830438)　[对照表 I](https://patents.google.com/patent/US12482520B2/en#description)

单核 AE 目标为 > 2 TOPS/mm²。两行均按 Macro 口径折算。汇总 16 核时，阵列峰值算力和 Macro 面积均增加至 16 倍，面效仍为 13.0 TOPS/mm²。完整芯片的物理面效还须计入共享存储、外围逻辑与互连面积。
<!-- macro-ae:end -->

单个独立 Cluster 任务域对应一核。单核与整片的 TOPS 均为 INT8 理论峰值，整片取整方式与表 1 一致。单核 EE 采用阵列 MAC 动态口径，按每 MAC 的 2 个操作除以动作能量换算，覆盖阵列内部计算。整片 EE 采用单片执行 8-token LLaMA3-8B FFN 的有效运算数除以整段 FFN 的动态能量，包含已建模的存储与搬运。

SOW 目标为单核 AE > 2 TOPS/mm²、单核 EE > 20 TOPS/W、16 核 Die 输出算力 128 TOPS、Die EE > 2 TOPS/W。上述 FFN 工作点的有效输出为 195.14 TOPS，平均动态功耗为 16.72 W。[单片指标计算](../../../src/models/single_chip_energy.py) · [CIM 能耗系数](../../../configs/energy/profiles/cim_tsp.json)

[逐点数据、动态能耗分项、时延分项与容量记录](figure-data.json)

## 复现

在工程根目录用 PowerShell 运行以下命令。绘图依赖 Matplotlib、NumPy 和中文字体。硬件、网络和动态能耗分别使用 [硬件配置](../../../configs/hardware/)、[互连配置](../../../configs/system/) 和 [能耗系数](../../../configs/energy/profiles/)。

```powershell
foreach ($arch in 'ascend','tpu','tsp','cim_tsp') {
    python scripts/phase2_cases.py $arch llama3_70b --ascend-tpu-chips 8
    python scripts/phase2_cases.py $arch deepseek_r1 --ascend-tpu-chips 8
    python scripts/phase2_cases.py $arch llama3_70b --batch 1 --length 4096 --breakdown --ascend-tpu-chips 8
    python scripts/phase2_cases.py $arch deepseek_r1 --batch 1 --length 131072 --breakdown --ascend-tpu-chips 8
}
foreach ($workload in 'llama3_8b_ffn','deepseek_r1_expert_ffn') {
    python scripts/run_single_chip_energy.py --workload $workload --batches 1 8 32 64 --output-dir results/phase2/energy/$workload
}
python scripts/plot_phase2.py --ascend-tpu-chips 8
```

仅更新表 6 的 Macro 面效时，在工程根目录运行 `python scripts/phase2_ae.py` 即可复用已保存的逐点数据。如需同步现有 Word 交付件，使用安装了 python-docx 的 Python，并追加 `--docx "交付件的完整路径.docx"`。
