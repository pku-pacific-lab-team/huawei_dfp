# Issue #5 · 动作计数盘点

本次只盘点计数，不绑定能耗系数。以默认四架构 × 两模型整模 Decode 为主（batch=1、两步，LLaMA 初始 KV=4096、DeepSeek-R1 初始 KV=131072），另核对四架构各 26 个独立算子样例，以及四个跨 K / 存储策略用例。八组整模均对照 `count` 和 `timing`；按逐片、逐步、逐层或实际调用次数展开 profile 后，有效 MAC 和 `step_totals` 对账一致，两种模式逐节点动作计数一致。

## 逐架构覆盖

| 架构 | 整模 `action` 记录种类 | 加入补充用例后的 `action` 记录种类 | 已观察到的计算、存储和搬运动作 |
| --- | ---: | ---: | --- |
| Ascend 910 | 50 | 77 | Cube MAC；Vector 算术、归约、转换与非线性；HBM、L2、UB 读写；L1→L0A、L1→L0B、L0C→UB 搬运 |
| TPU v4 | 51 | 77 | MXU 补齐 MAC；Vector 算术、归约、转换与非线性；HBM、CMEM、VMEM 读写，含 VMEM 部分和、最终写入与导出 |
| TSP | 55 | 69 | MXM 补齐 MAC、跨 SuperLane 归约和 LW 目标寄存器写入；VXM 算术、归约、转换、非线性及跨 K 加法；MEM 读写和各方向 stream |
| CIM-TSP | 64 | 78 | CIM Macro 补齐 MAC 和内部动作；VXM 算术、归约、转换、非线性及跨 K 加法；跨 SuperLane 归约；Core 结果缓冲和 MEM 读写、各方向 stream |
| 合计 | 220 | 301 | 不含 CIM 的 4 条 `summary` 和 1 条 `reference` 记录种类 |

同一组件的不同原生计数项（如 VMEM 部分和读与导出读）、精度、单位和计数口径分别保留。补充用例覆盖独立 KV 读写阶段、向量输入输出搬运、跨 K、CMEM bypass 和 CIM 串行装载等路径。合入 Issue #6 后，重新盘点了分组注意力中的布局转换和片内访存动作。

| 动作族 | 原始字段示例 | 当前计数口径 |
| --- | --- | --- |
| 矩阵 | `cube_mac`、`matrix_mac`、`mxm_mac`、`issued_mac` | 单位为 MAC，均按各架构的原生规则记录补齐后发出量。有效工作量和发出量是两个视图，不能相加。 |
| 向量和非线性 | `int32_add`、`fp32_add`、`fp32_sub`、`fp32_mul`、`fp32_max`、`fp32_exp`、`fp32_rcp`、`fp32_rsqrt`、`boundary_to_fp32`、`boundary_to_int8` | 前八项单位 `op`；转换以 `element` 计。不是硬件指令数或切换次数。跨 K / 跨 SuperLane 的加法保留原字段及单位。 |
| 存储和片内搬运 | `hbm_read_bytes`、`l2_fill_bytes`、`ub_dma_write_bytes`、`cmem_read_bytes`、`vmem_psum_read_bytes`、`mem_read_weight_bytes`、`activation_stream_bytes` | 单位 `byte`，区分逻辑载荷和补齐载荷；端点和搬运计费边界见[动作映射](energy-mapping.md)。 |
| TSP MXM 局部动作 | `mxm_psum_add_ops`、`lw_register_write_bytes` | 每个 K tile 按活跃 SuperLane 数减一计每个补齐输出的部分和加法。LW 对新装载的补齐权重计目标寄存器写入字节。 |
| CIM 内部 | `program_bytes`、`program_wordlines`、`context_programs`、`context_switches`、`launches`、`bit_serial_cycles`、`activation_capture_bytes`、`result_bytes`、`weight_word_bit_products`、`local_tree_adds`、`shift_accumulates` | `result_bytes` 记录归约前的 Macro 输出流量，用于诊断。`bit_serial_cycles` 记录各 Macro 的逐位动作。计费归属见[动作映射](energy-mapping.md)。 |
| CIM Core 结果缓冲 | `result_buffer_write_bytes`、`result_buffer_read_bytes` | 每个 K tile 在块内 K 归约后，按有效 INT32 输出计一次写和一次读。 |

## 补齐后才能计费的边界

- **存储和互联的物理事务缺失。** HBM/SRAM 计数有逻辑或补齐字节，但没有总线 burst、SRAM bank/access 事务等依据。TSP / CIM-TSP 没有片外权重供给计数。片内搬运用已有的端点及 stream 动作；跨半片交接和重排没有独立的物理动作计数。
- **`timing` 有用时，没有组件级活动/驻留计数。** 整模可读到每节点周期、波次最慢单元周期和零通信耗时下的关键路径，但不能据此推断 SRAM、Macro 支持逻辑或其他组件分别 active / idle 多久。整片漏电也不能把各算子时间直接相加当作芯片驻留时间。
- **跨片通信暂不计费。** 计算报告配套的通信清单记录 PP、TP、专家分派与返回等逻辑载荷和依赖。Issue #6 的系统回放另外提供物理链路和端点计数，留待接入能耗汇总。

**已修复：TPU 的补齐 MAC。** 原生报告 schema 14 将已有的 `work_counts.issued.operations / 2` 写入 `matrix_mac`，算子及整模沿用该动作；缺失 MXU 几何时标为 `unavailable`。跨 K / CMEM bypass 示例仍有 1,638,400 个有效 MAC，动作记录为 52,428,800 个补齐 MAC。周期与搬运量不变。

## 复现和逐项核对

运行 `python scripts/inventory_issue5_actions.py`。脚本重新生成八组整模的 `count` / `timing` 报告、104 份独立算子报告及四个变体，生成 `results/issue5/action-inventory/action_inventory.json`。整模 `timing` 使用 `--no-auto-tile`，与 `count` 对照同一分块。用 `--reuse-reports` 可仅从同目录现有报告重建清单。

清单的每一行保留架构、原生动作名、组件、动作类别、精度、单位、计数口径、角色、语义属性和观察到的报告作用域。`examples` 给出代表报告、JSON Pointer 和原始计数；`full_totals` 是按实际调用次数展开后的每个整模合计。父节点名和重复次数只用于追溯，不作为动作种类。保留 `reference` / `summary` 供对账，但不纳入 `action` 种类。明细和批量原始输出均可再生，留在 Git 忽略目录，不提交。
