# Issue #5 · 动作到能耗系数的映射

离线审计和运行时汇总共用同一套计费动作、单位和边界。以动作盘点为输入，用精确的系数键 `architecture + component + action + attributes`。同一个计费动作可以有多条来源，报告保留原始组件、字段和计数口径。[动作盘点](action-coverage.md) · [映射规则](../../configs/energy/action_mapping.json) · [系数格式](../../configs/energy/coefficient_profile.schema.json)

## 计费类别与单位

| 计费行为 | 来自哪些动作 | 系数单位和边界 |
| --- | --- | --- |
| 数字 INT8 MAC | Ascend `cube_mac`、TPU `matrix_mac`、TSP `mxm_mac` | `pJ/MAC`，使用补齐后的发出量。第一版每次计 8 位乘法和 INT32 累加的算术能耗。阵列内搬运、局部寄存器、独立 SRAM 和链路在此系数范围外。有效 MAC 用于对账。 |
| 向量 / 非线性 | INT32 ADD、FP32 ADD/SUB/MUL/MAX/EXP/RCP/RSQRT；跨 K 或跨 SuperLane 的加法 | `pJ/op`，每个操作分别取系数；`add` 和 `op` 对单次加法按 1:1 转换。保留 VXM 与跨 SuperLane 归约的组件区别。不把时序中的 EXP 等价工作量当作能耗倍率。 |
| 数据类型转换 | `boundary_to_fp32`、`boundary_to_int8` | `pJ/element`，按转换方向分开。现有计数未可靠区分所有输入精度，先要求显式的混合来源精度代理。 |
| SRAM 端点读 / 写 | Ascend L2、UB；TPU CMEM、VMEM；TSP / CIM-TSP MEM | `pJ/byte`，读写分开。**TPU 的 CMEM 和 VMEM 共用 `tpu/shared_sram/read`、`tpu/shared_sram/write` 两个系数键**；两层的计数和来源不合并丢弃。这是第一版简化，不等于实际 SRAM 能耗相同。 |
| HBM 读 / 写 | Ascend、TPU 的 HBM 端点字节 | `pJ/bit`，字节乘 8，仍是建模载荷口径，不是物理总线传输位数。系数需要说明是否包含 HBM 控制器和 I/O，不能与相同开销重复计费。 |
| 片内搬运 | Ascend L1→L0A、L1→L0B、L0C→UB；TSP/CIM 的 stream；TSP 的 `lw_register_write_bytes` | Ascend 每个路径字节计源 SRAM 读和目的 SRAM 写，两端统一复用 UB 系数。Stream 按已补齐字节 × 8 计费，每 32 bit 用一次寄存器更新作单级代理。TSP 每装载 4 B 权重计一次 LW 目的寄存器写入。源 MEM 读和 stream 由各自动作计费。 |
| TSP MXM 跨 SuperLane 归约寄存器 | `mxm_psum_add_ops` | 每次块内 INT32 部分和加法计两次寄存器读和一次写，单位 `pJ/op`。加法算术由 `mxm_mac` 的乘加系数覆盖，跨 K tile 的 VXM 加法另计。 |
| CIM 阵列 / 结果缓冲 / 编程 | `issued_mac`、`result_buffer_read_bytes`、`result_buffer_write_bytes`、`program_bytes` | 阵列采用 `pJ/MAC`，其余采用 `pJ/byte`。每个 K tile 归约后的有效 INT32 结果在 768 B Core 缓冲中写、读各一次。LW 编程使用选中权重槽的 bank 写入先验。 |
| CIM 输入捕获 / 权重槽位切换 | `activation_capture_bytes`、`context_switches` | 每 4 B 捕获数据按一次外围 32 位寄存器读计费。每个 Macro 槽位选择事件按一次 context 本地 16 位单 bank 读估算，单位分别为 `pJ/byte` 和 `pJ/switch`。 |

**SRAM 的单位换算。** CACTI 若给出 `E_read_pj_per_access` 和 `E_write_pj_per_access`，用各自声明的参考访问宽度换算：`pJ/byte = pJ/access ÷ (access_width_bits / 8)`。近似假设每个参考访问为满宽，把系数应用于报告的建模载荷字节；这不等价于逐 SRAM bank/access 计费。TPU 共用代理仍要记录代表 SRAM 的容量、位宽、bank、端口和满宽假设。不要平均两个来源不一致的估计，也不要因总线宽度补算未建模事务。

Issue #6 的分组注意力新增 HBM 布局转换。已计数的逻辑与补齐载荷分别使用现有 HBM 及 UB／VMEM 端点读写系数。系数数值和计费边界沿用原表。

## 排除项与缺口

- `reference` 和 `summary` 只对账。CIM 的 bit products、本地树加法、移位累加、launch 和 bit-serial 计数归入阵列口径，编程 wordline 和 context program 归入权重编程口径。归约前的 `result_bytes` 保留作诊断，跨 SuperLane 加法及下游 MEM 读写各有独立计费动作。
- Vector 系数包含局部寄存器访问的代理，CIM 输入捕获按外围寄存器读单列。其余未观测的寄存器活动、静态/漏电活动、未观察到的 SRAM 端点、跨半片搬运和 TSP 片外供给仍是缺口。
- 系统通信按 Issue #6 回放得到的逐跳载荷或帧字节计费。PP / TP / EP 的逻辑张量清单用于核对通信覆盖。缺少适用系数的正计数动作会记录为未覆盖，系统能耗汇总标为 `partial`。[系统能耗口径](README.md#系统能耗评估)

## 数据分层

| 层 | 最少要记录的字段 |
| --- | --- |
| 原始估计 | 记录键、原值及单位、组件和读写方向、精度/几何/活动率、选中的 query 或原始数据行、来源工艺与 V-f、包含/排除范围、工具 revision 或文献定位。无法确认的工作条件明确记未知。 |
| 转换与映射 | 引用原始记录；声明输入单位、单位变换公式、scaling 因子及来源、未建模因素与不确定性、目标 `12 nm / 1 GHz`、输出单位与计费边界。运行时动作映射单独保存在 `action_mapping.json`，不依赖 estimator。 |
| 冻结 profile | 每架构一张表，写主来源体系、固定目标点、计费策略；系数行写组件、动作、属性、`pJ/单位`、允许的计数口径、边界、值、状态和转换记录引用。来源可为 estimator、文献代理或实测，但缩放到目标点的值标 `scaled_estimate`（模型派生），不标实测。缺失用 `value: null`、`status: unavailable`，不填零。 |

HBM2 可沿用外置存储器的文献工作条件。此类 HBM 读写系数记为 `origin: literature_proxy` 和 `target_evidence: source_operating_point`，保留来源的工艺及 I/O 边界。

SRAM CIM 阵列 MAC 沿用 Qwen3 FFN 项目的 7 nm 参考值。此系数记为 `origin: project_reference` 和 `target_evidence: source_operating_point`，仅按 `issued_mac` 计阵列计算。

运行时加载器拒绝重复系数键，并按动作映射校验单位、计数口径和计费边界。占位系数和不匹配的动作标为未计费。目标 1 GHz 作为系数表元数据，计时沿用本次仿真的硬件配置。

## 旧能耗字段迁移

旧名取自历史提交 `e5d3bfa` 的 `configs/energy/`，不是现行配置。本表只映射**含义**，不搬数值，不恢复旧读取路径。

| 旧字段 | 新计费行为或处置 |
| --- | --- |
| `cube_compute_power`、`mxm_int8_op_power` | 数字 `int8_mac`；旧项可能按 OPS 计，必须逐来源核对 `1 MAC = 2 OPS`，不能直接复用旧值。 |
| `tpu_flop_power`、`cim_local_read_power`、`weight_prog_power` | 历史 CIM 字段。阵列和编程对应 `macro.int8_mac` 与 `macro.weight_program`，旧的 Macro 读出代理由 `cim_result_buffer.read` 和 `cim_result_buffer.write` 取代。 |
| `vect_flop_power`、`vxm_op_power` | 对应明确精度和操作的 Vector/VXM 系数；不能作为全部非线性和转换的通用乘数。 |
| `sram_read_power`、`sram_write_power`、`l0_sram_*`、`l1_sram_*` | 对应 SRAM 端点读/写。Ascend 已落在复合搬运边界里的 L0/L1 访问不再单收；未计数的独立访问保持缺口。 |
| `dram_read_power`、`dram_write_power` | HBM 端点读/写，按建模载荷 bit；来源须重新核对具体 DRAM 类型和 I/O 边界。 |
| `stream_hop*_power`、`noc_hop_power`、`weight_install_power` | 区分片内 stream、链路与 MXM 本地安装。历史 per-hop 项不能直接用于当前的 per-bit 载荷。 |
| `accmu_flop_power`、`reduce_collect_power`、`reduce_buffer_rw_power`、`sxm_*` | 使用已建模且非重叠的归约加法或独立端点计数；不把归约缓冲、SXM 或 AccMU 当作已有独立动作。 |
| `*_standby_*`、`*_leak_power`、`fabric_*`、`clock_*`、`control_*`、`inactive_retention_factor` | 活动及静态能耗留待计数、时窗与来源确认，不迁移为动态动作系数。 |
| `mxm_fp16_op_power`、`weight_prog_bw_gbps` | 前者不在当前 INT8 GEMM 范围，后者是带宽而非能耗系数。 |

## 覆盖验收

```powershell
python scripts/inventory_issue5_actions.py
python scripts/check_issue5_energy_mapping.py
```

审计输出在 Git 忽略的 `results/issue5/action-inventory/energy_mapping_audit.json`。审计检查每条记录是否恰好匹配一条规则，保留原始字段和代表报告，并输出去重后的系数需求。当前 306 条记录中，**292 条映射到 81 个系数键**（Ascend 20、TPU 15、TSP 22、CIM-TSP 24），14 条仅供对账。[运行时 profile](../../configs/energy/profiles/)
