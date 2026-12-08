# Issue #5 · 代表性计算与存储能耗系数

覆盖三个数字矩阵单元、四种架构的 Vector/VXM 算术与类型转换、四组普通 SRAM 几何、HBM2 读写、TSP/CIM-TSP stream 及 SRAM CIM 文献交叉检查。原始能耗、单位换算和目标点草案各有可追溯记录。

## 数字 INT8 MAC

Ascend Cube、TPU MXU、TSP MXM 的动作映射都使用 `INT8 × INT8 → INT32`。这里采用统一的 Aladdin 算术分解，每个 MAC 计一次 8×8 乘法及一次 32 位加法。TPU 和 TSP 的位宽是仿真器工作负载口径。

| Aladdin 40 nm / 5 ns 查询 | 40 nm 原始估计 | 12 nm 能耗估计 |
| --- | ---: | ---: |
| 8×8 乘法 | 0.539375 pJ/op | 0.079639 pJ/op |
| 32 位加法 | 0.085700 pJ/op | 0.012654 pJ/op |
| 算术小计 | 0.625075 pJ/MAC | 0.092293 pJ/MAC |
| 32 位寄存器访问 | 0.288000 pJ/access | 0.042523 pJ/access |

Aladdin CSV 提供各 primitive 的 5 ns 表项，源 VDD 未知。采用 Stillmaker–Baas 模型，在 32/45 nm 间对 40 nm 插值，在 10/14 nm 间对 12 nm 插值。以 **0.8 V** 为两端共同的模型参考电压，取 `P_12(0.8) / P_40(0.8) = 0.1476507375`，其中 `P(V) = aV² + bV + c`。独立的电压平方比因子因此为 1。0.8 V 是模型参考电压，Aladdin 表项的供电条件仍未知。[hwcomponents 修正版插值和能耗函数](https://github.com/Accelergy-Project/hwcomponents/blob/e67d7f10ee7210d265300d092d25e1b5f82dafba/hwcomponents/scaling/techscaling.py#L42-L169)

第一版 `digital_mac` 直接采用 **0.092293 pJ/MAC**，乘以补齐后的 issued MAC 数。该值覆盖乘加算术，阵列内搬运与局部寄存器活动留作未覆盖项。1 ns 目标时序独立记录。

## Vector/VXM 算术

四种架构的 Vector/VXM 共用一套标量能耗代理，每个系数计入数据通路局部寄存器。Aladdin FP32 ADD、MUL 和 32 位 bitwise 在 40 nm、5 ns 下通过 ERT 与原始表对账，shifter 直接取同条件的 CSV 表项，作为 32 位移位代理。FP32 SUB 使用 FP32 ADD 的能耗。

对每个步骤假设中间结果写入局部寄存器。二元算术按两读一写，固定常量的初值、位操作和移位按一读一写。Aladdin primitive 自身的流水线活动由其表项覆盖。SRAM 端点和链路由各自的动作计数计费。

| 操作 | 组合和每元素局部寄存器访问数 | 40 nm 估计 pJ/op | 12 nm 估计 pJ/op |
| --- | --- | ---: | ---: |
| INT32 ADD | 1 次整数 ADD，3 次寄存器访问 | 0.949700 | 0.140224 |
| FP32 ADD | 1 次浮点 ADD，3 次寄存器访问 | 8.792000 | 1.298145 |
| FP32 SUB | 1 次浮点 SUB，3 次寄存器访问 | 8.792000 | 1.298145 |
| FP32 MUL | 1 次浮点 MUL，3 次寄存器访问 | 25.264000 | 3.730248 |
| FP32 EXP | 7 MUL + 5 ADD + 1 SUB，再计舍入与指数调整，51 次寄存器访问 | 234.795920 | 34.667791 |
| FP32 RCP | 4 MUL + 2 SUB，另计一次整数减法作为 bit seed 代理，20 次寄存器访问 | 119.301700 | 17.614984 |
| FP32 RSQRT | 8 MUL + 2 SUB，再计整数减法和移位，34 次寄存器访问 | 221.350220 | 32.682523 |
| FP32 MAX | 比较和选择使用 1 次 FP32 ADD 的能耗代理，含 3 次寄存器访问 | 8.792000 | 1.298145 |
| CIM-TSP 跨 SuperLane INT32 ADD | 复用 VXM INT32 ADD 和 3 次局部寄存器访问，保留独立动作键 | 0.949700 | 0.140224 |

EXP 的舍入用一次整数加法、一次移位和一次 bitwise mask 估算。指数调整用一次整数加法和一次 bitwise 操作估算。RCP 初值采用对正的正规 FP32 输入的整数减法代理。源估计记录保存每个步骤、primitive 次数和能耗小计。算术和寄存器项沿用 **0.1476507375×** 的数字逻辑缩放。系数按现有 Vector/VXM 时序模型使用，目标点时序与架构专用指令的精度待验证。[EXP 和 RSQRT 时序拆分](../../ARCHITECTURE.md#tpu-vector-service) · [RCP 时序配置](../../configs/execution/vector.json)

类型转换沿用 `precision_policy=mixed_source_proxy`。按每元素收费，局部寄存器活动随复用的 primitive 计入。转 INT8 的现有时序预算为 3 个等效操作，能耗模型分别估计上下限的两次比较选择。[类型转换时序配置](../../configs/execution/blocks.json)

| 动作 | 能耗代理 | 40 nm pJ/element | 12 nm pJ/element |
| --- | --- | ---: | ---: |
| 转 FP32 | 1 次 FP32 ADD，包含 3 次局部寄存器访问 | 8.792000 | 1.298145 |
| 转 INT8 | 1 次 FP32 MUL 做缩放，复用 EXP 的舍入代理，再计 2 次 MAX 代理做限幅，共 16 次局部寄存器访问 | 45.942220 | 6.783403 |

## 普通 SRAM

CACTI 采用插件直接支持的 22 nm 节点、`itrs-lstp` 的 cell 和外围、模型 VDD 0.8 V、300 K。每次查询一个 bank 和一个读写端口。以满宽参考访问换算，`pJ/byte = nJ/access × 1000 ÷ (访问位宽 / 8)`。单位能量应用于该 SRAM 端点的建模字节。

| 映射键 | 查询几何及依据 | 读 pJ/B | 写 pJ/B | 源节点随机访问周期 |
| --- | --- | ---: | ---: | ---: |
| Ascend `l2` | 128 KiB × 128 bit。从 32 MiB 芯片容量假设拆成 256 个 bank | 0.740375 | 0.655094 | 0.966 ns |
| Ascend `ub` | 32 KiB × 256 bit。从 256 KiB/core 假设拆成 8 个 bank，8 × 32 B 与配置的 Vector 服务宽度一致 | 0.222999 | 0.379172 | 0.831 ns |
| TPU `shared_sram` | 512 KiB × 256 bit。假设 16 MiB VMEM 由 32 个 bank 组成，(32 × 32 B) 与 VMEM 模型的 1024 B/cycle 一致。CMEM 共享该读写系数 | 1.307197 | 1.221919 | 2.015 ns |
| TSP 和 CIM-TSP `mem` | 64 KiB × 128 bit。128 KiB/tile 含两个 bank，单方向 320 B/cycle ÷ 20 tiles = 16 B/tile | 0.560368 | 0.475089 | 0.966 ns |

Ascend 和 TPU 的 bank 划分及端口形态是代理。已知芯片或核心容量及聚合服务率，物理阵列组织仍需核实。TSP/CIM-TSP 共用硬件配置里的 MEM 几何，CACTI 查询按单 bank 的满宽参考访问计费。源节点的随机访问周期用于判断时序风险，尤其需要核对 TPU VMEM 代理在 12 nm 的流水线或 bank 假设。

CACTI 插件对低于 22 nm 的读写能耗乘以 `sqrt(目标节点 / 22)`，12 nm 因子是 **0.7385489459**。该规则沿用参考查询的随机访问周期，直接用于能耗缩放，电压因子保持 1。1 GHz 只用于和 1 ns 目标周期比较。[CACTI 插件的低于 22 nm 分支](https://github.com/Accelergy-Project/accelergy-cacti-plug-in/blob/291018b12cc9cd467168973fc47528670e1480ce/cacti_wrapper.py#L222-L255)

| 映射键 | 12 nm 读 pJ/B | 12 nm 写 pJ/B | 1 ns 代理核对 |
| --- | ---: | ---: | --- |
| Ascend `l2` | 0.546803 | 0.483819 | 0.966 ns，草案可用 |
| Ascend `ub` | 0.164696 | 0.280037 | 0.831 ns，草案可用 |
| TPU `shared_sram` | 0.965429 | 0.902447 | 2.015 ns，记录为时序缺口，读写能耗草案可用 |
| TSP / CIM-TSP `mem` | 0.413859 | 0.350877 | 0.966 ns，草案可用 |

### Ascend 的 SRAM 端点搬运

`L1→L0A`、`L1→L0B` 和 `L0C→UB` 各按每个补齐后的路径字节计一次源 SRAM 读和一次目的 SRAM 写。L1、L0A/B/C 和 UB 统一复用上面的 UB 读写代理，三条路径均为 **0.164696 + 0.280037 = 0.444733 pJ/B**。这些端点访问随路径计费，片内连线和路由留作未覆盖项。

## HBM2 读写

Ascend 和 TPU 的 `hbm.read`、`hbm.write` 均采用 AttAcc 的 GPU HBM 访问代理 **3.59 pJ/载荷 bit**，即 **28.72 pJ/载荷 byte**。该值合计 ACT/PRE、阵列读写、两段片内搬运、TSV 与 interposer I/O 六项。AttAcc 的模型以 *Fine-Grained DRAM* 为参考，系数表未单列 ECC。待机、刷新和主芯片内存控制器功耗位于此代理的计费范围之外。[AttAcc 系数表](https://github.com/Bwoah-Kimi/attacc_simulator_mod/blob/9d23e0266d36408610e0212823e5219bcda36e0a/src/config.py#L27-L52) · [Fine-Grained DRAM, MICRO 2017 §2.1](https://d1qx31qr3h6wln.cloudfront.net/publications/MICRO_2017_Fine_Grained_DRAM.pdf#page=3)

读写使用同一个代理值，并保留独立的系数键。该值标记为 `literature_proxy` 与 `source_operating_point`，按建模载荷字节乘 8 计费。系统通信的 HBM 端点及归约存储同样使用这两条系数。

## TSP 与 CIM-TSP stream 和 MXM 权重安装

12 条 stream 路径共用单级寄存器代理。每条已计数路径上，每传 32 bit 按一次 32 位寄存器更新计费。沿用 Aladdin 的寄存器表项和逻辑缩放，得到 **0.0425234 pJ/次 ÷ 32 bit = 0.00132886 pJ/bit**，即 **0.0106309 pJ/B**。按 stream 补齐后的流量计费，并保留路径和方向。

该代理覆盖传输中的一次寄存器更新。源和目的 MEM、Vector/VXM 本地寄存器活动及 MXM 权重安装属于各自的动作。物理 hop 数、连线驱动和路由选择仍未建模。

TSP `weight_buffer_to_mxm.install` 对每 4 个 LW 装载字节计一次 MXM 目的权重寄存器写，使用同一寄存器 primitive，得到 **0.0106309 pJ/B**。计数 `lw_register_write_bytes` 按实际装载的补齐权重记录，复用驻留权重时无需再次写入。源 MEM 读和 stream 分别计费，IW 只切换寄存器 bank。

TSP 在一个完整 K320 tile 中，每个输出跨 20 条 SuperLane 合并，计 19 次归约加法。各次加法的算术能耗归入现有数字 MAC 预算。额外用两次 32 位寄存器读和一次写代理归约端点，得到 **0.127570 pJ/次**，应用于 `mxm_psum_add_ops`。CIM-TSP 的跨 Macro 归约采用同一套寄存器访问，加法算术在 CIM 阵列外单列。[TSP 架构 §6.7](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/700b6e6509b1742878091382df0d0df3e92732e1/docs/public/tsp_architecture_doc_20260805.md#L397-L411)

## TPUv4i 与 SRAM CIM 的独立参考

- TPUv4i 论文 Table 2 给出 45 nm 与 7 nm 的通用 ADD/MUL 能耗，从中得到 8 位乘法与 32 位加法的小计分别为 0.300 和 0.100 pJ。SRAM 行按 64 bit/access 给出 8 KB、32 KB 和 1 MB 三种容量。表中没有 VMEM/CMEM 的独立 read/write、阵列寄存器或完整非线性动作边界。脚注还说明 45 nm 的 1 MB SRAM 是单 bank，7.1× 差值包含组织影响。当前 TPU 草案采用统一 estimator 来源，Table 2 用于交叉检查。[TPUv4i Table 2 和脚注](https://markgottscho.com/cv/papers/2021_NJouppi_ISCA.pdf#page=3)
- DFP 的 7 nm 系统估算按 36 TOPS/W 和 2 OPS/MAC 得到 0.05556 pJ/MAC。该范围包含执行 MAC 时的权重阵列动态能耗，结果读出及权重编程是否包含仍不明确。[DFP 系统评估 §4.2](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/13a69e1d85785c55f7140283584cafcb12580928/docs/public/dfp_system_evaluation_20261111.md#L188)

### SRAM CIM 阵列 MAC

CIM-TSP 的 `macro.int8_mac` 采用 Qwen3 FFN 的 **30.3 TOPS/W** 项目参考值。按 **2 ops/MAC** 换算为 **0.0660066 pJ/MAC**，乘以 `issued_mac`。Qwen3 FFN 将计费范围定义为 INT8 阵列 MAC，并将 **7 nm、0.8 V、800 MHz** 设为参考配置。Corsair 6 nm 硅片为项目选值的参考背景。此系数保留原工作点，标记为 `project_reference` 和 `source_operating_point`。[Qwen3 FFN 参考配置](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/18c3bd6b66d71027de85e4f04d1b024ef924a9d6/tools/qwen3_ffn_cim_eval/cim_energy_7nm.corsair.json#L28-L35)

### SRAM CIM 读出与权重编程

每个 K tile 在块内归约后，将有效 INT32 结果写入 768 B Core 缓冲，再读取一次。固定版本的 CACTI 按单份缓冲查询，几何为 96 行 × 64 bit，单 bank、单读写端口。22 nm 的读写原值分别为 **0.336343 和 0.634648 pJ/次**。除以满宽 8 B，再乘 `√(12/22)`，得到 **0.031051 pJ/B（读）**和 **0.058590 pJ/B（写）**，分别应用于 `result_buffer_read_bytes` 和 `result_buffer_write_bytes`。归约前的 `result_bytes` 用于诊断。跨 SuperLane 的加法、跨 K tile 累加和对 MEM 的写回各自计费。[CIM Core 设计](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/docs/legacy/patent-idea-review.md#L530-L539) · [Qwen3 FFN 参考查询](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/0478d7c2512abb6f7e82ef58383089b2b4d2da25/tools/qwen3_ffn_cim_eval/cacti_direct.py#L64-L65)

LW 编程选中一套 512 B 权重槽，每条 32 B wordline 同时写入 16 个 bank，每个 bank 写 2 B。目标 bank 为 16 行 × 16 bit。固定版本的 CACTI 使用 22 nm、64 行 × 32 bit 的单 bank 参考查询，写能耗为 **0.23944 pJ/次**。按插件规则乘位宽因子 `0.7 × (16/32) + 0.3`、深度因子 `(16/64)^0.78` 及工艺因子 `√(12/22)`，得到 **0.0194918 pJ/B**，约 **0.62374 pJ/条 wordline**。计数采用 `program_bytes`。源 MEM 的读写、搬运与阵列 MAC 按各自动作计费。[原始查询、几何与缩放](../../configs/energy/profiles/source-estimates.json)

### CIM-TSP 激活捕获与权重槽位切换

`activation_capture_bytes` 使用 Macro 外围寄存器读代理。复用 Aladdin 单次 32 位寄存器访问的 **0.0425234 pJ**，每 4 B 计一次读，得到 **0.0106309 pJ/B**。一次 16 B 的激活捕获计 **0.170094 pJ**，归入片上存储。

`context_switches` 当前按 Macro 记录槽位选择。每次选择用被选中 context 的单个本地 bank 读作为能耗代理。沿用 LW 的 **16 行 × 16 bit** bank 几何，固定 CACTI 的 22 nm、64 行 × 32 bit 参考查询得到 **0.14333 pJ/read**。乘位宽因子 `0.65`、深度因子 `(16/64)^0.78` 和工艺因子 `√(12/22)`，得到 **0.0233358 pJ/switch**。这是 Core 级 active 指针切换的能耗代理，作用于仿真器已记录的 Macro 事件。权重数据读取、共享 MEM 访问和 LW 编程属于各自的计费边界。[CIM IW 设计](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/docs/legacy/patent-idea-review.md#L649-L669) · [CACTI 原始读值](../../configs/energy/profiles/source-estimates.json)

## 生成和目标点草案

在 Linux 或 WSL 使用同一[工具链环境](README.md#复现工具链验证)。先生成动作清单，再运行原始估计生成器，后续可以直接复用现有动作清单。

```bash
python scripts/inventory_issue5_actions.py
python scripts/generate_issue5_energy_priors.py --freeze-profiles results/issue5/frozen
```

输出在 Git 忽略的 `results/issue5/energy-priors/`。主要产物为源节点 ERT、各 SRAM 的 CACTI 配置与原始输出、`source-estimates.json`、`target-conversions.json` 和四份 `*.draft-profile.json`。81 条草案对应动作审计里的精确键，包括 4 条 MAC、10 条普通 SRAM 读写、33 条 Vector/VXM 算术、8 条类型转换、4 条 HBM 读写、12 条 stream、2 条 TSP MXM 寄存器动作、3 条 Ascend SRAM 端点搬运及 5 条 CIM 结果缓冲读写、编程、捕获和切换。

转换记录附有源值、适用工艺、电压假设和时序依据。其中 76 个片内键标为 `scaled_estimate`，4 个 HBM 读写键沿用文献值，1 个 SRAM CIM 阵列 MAC 键沿用 Qwen3 FFN 项目参考值。

四份草案均已通过系数 schema 校验。数字逻辑因子与固定 revision 的 hwcomponents 函数一致。四组 SRAM 的读写与固定 CACTI 插件直接查询 22 nm 和 12 nm 的结果一致。两次独立生成的查询配置、ERT、CACTI 原始输出和 JSON 逐字节一致。

`--freeze-profiles` 在需求键全部可用时导出四份运行时 profile 和两份来源文件。可先导出到 `results/issue5/frozen/`，对照[仓库中的运行时表](../../configs/energy/profiles/)核对差异。
