# Issue #5 · Action-based 能耗模型工作计划

已完成[动作盘点](action-coverage.md)、[计费映射](energy-mapping.md)和 [81 条离线系数的冻结](../../configs/energy/profiles/)。Ascend 910、TPU v4、TSP、CIM-TSP 的 LLaMA3-70B / DeepSeek-R1 Decode 报告均包含已建模动态能耗。现有仿真器负责切分、调度、周期和动作计数。能耗层读取实际执行后的动作和系数。[Issue #5](https://github.com/pku-pacific-lab-team/huawei_dfp/issues/5)

## 1. 盘点整模动作，确定覆盖范围

- [x] 用四架构 × 两模型的默认整模 Decode 跑 `--mode count`，从 `profiles[].nodes[].action_counts` 提取动作。按芯片、Decode 步、层和实际调用次数展开 profile 引用；不能把共享 profile 只算一次，也不能把 `step_totals` 的 MAC 或 KV 字节再次累加。
- [x] 结合现有算子用例和非默认执行路径补齐覆盖，例如向量归约与非线性、精度转换、KV/RoPE、MoE 路由与合并、跨 K 累加和 CIM 编程/读出。不用单个 GEMM 或默认场景定义整张系数表。对活动周期或驻留时间相关项另从 `timing` 取数；没有相应计数就标为缺口。
- [x] 交付一份去重后的动作覆盖表：按架构、组件、动作、精度/属性、单位及计数口径分组，保留代表用例和原始计数路径，并说明计数缺口。区分有效 MAC 与补齐后发出的 MAC、逻辑搬运与实际传输、动作与 `reference` / `summary`。是否可计费由下一步确定。

在仓库根目录运行，原始报告和逐项盘点清单写入已忽略的 `results/issue5/action-inventory/`。

```powershell
python scripts/inventory_issue5_actions.py
```

## 2. 定义计费边界和系数表

- [x] 复用现有 `ActionLedger`，定义动作映射、单位转换、计费边界和旧字段迁移。TPU 的 CMEM / VMEM 共用一对读写系数，原始计数分别保留。
- [x] 设计原始估计、转换与映射、运行时 profile 三层，以及 `architecture + component + action + attributes` 精确查询键。实际估计和转换记录留到下一阶段生成。
- [x] 定义 CIM 和搬运的防重账规则，按整模及补充用例检查唯一匹配。缺失的计数或必要系数标为 `unavailable`，不当作零。

## 3. 验证工具链，离线生成系数

- [x] 在 WSL Ubuntu 20.04 用固定 submodule 版本运行工具链 smoke。Accelergy 从 Aladdin 生成三个数字逻辑 primitive 的 ERT，并通过 CACTI 插件查询 SRAM read/write。五项均与原始数据逐项对账。
- [x] 已生成[片内计算和普通 SRAM 的 12 nm 能耗草案](representative-energy.md)，涵盖数字乘加、普通 SRAM、Vector/VXM 算术、非线性、类型转换及跨 SuperLane 加法，并核对 TPUv4i Table 2。数字 MAC 按每次发出的乘加计费。TPU CMEM／VMEM 共用读写系数，代理周期单独记录。
- [x] Ascend 和 TPU 的 [HBM2 读写先验](representative-energy.md#hbm2-读写)沿用外置存储器源条件。TSP/CIM-TSP 的 stream 采用单级寄存器代理。TSP LW 按实际装载字节计目标权重寄存器写入，两种架构对跨 SuperLane 归约采用相同的寄存器访问代理。Ascend 核内搬运采用源 SRAM 读加目的 SRAM 写。CIM-TSP 的每个 K tile 在归约后向 768 B Core 结果缓冲写一次并读一次。CIM LW 按权重槽 bank 几何估算写能耗，阵列 MAC 沿用 Qwen3 FFN 项目的 7 nm 参考值。向项目固定目标 **12 nm / 1 GHz** 转换的系数标为 `scaled_estimate/model_derived`，沿用源条件的系数单独标注。仿真器时钟独立于能耗系数的目标点。
- [x] 固定工具版本、primitive 查询记录及四架构运行时 profile。ERT 和原始工具输出通过离线命令重生成，四份 profile 和两份来源文件已逐字节复核。普通仿真只读取 JSON。

### 复现工具链验证

在 Linux 或 WSL 的仓库根目录执行。已验证 Python 3.12.7、GNU Make 与 g++ 11.5。四个顶层 submodule 需要已初始化。构建从 Git index 的 gitlink 导出固定源码，产物写入 Git 忽略的 `results/issue5/toolchain-smoke/`。

```bash
venv_dir=$(mktemp -d)
python3.12 -m venv "$venv_dir"
"$venv_dir/bin/python" -m pip install -r validation/issue5/toolchain-requirements.txt
"$venv_dir/bin/python" scripts/smoke_issue5_energy_toolchain.py
```

| 查询 | 数据与工作条件 | 动态能耗 |
| --- | --- | ---: |
| 8 位乘法 | Aladdin 40 nm，5 ns 表项，按位宽平方换算 | 0.539375 pJ/op |
| 32 位加法 | Aladdin 40 nm，5 ns 表项 | 0.0857 pJ/op |
| 32 位寄存器 access | Aladdin 40 nm，5 ns 表项，按位宽线性换算 | 0.288 pJ/access |
| SRAM read | CACTI 45 nm，64 KiB，256 bit，1 bank，1 个读写端口，300 K | 51.7987 pJ/access，1.618709375 pJ/byte |
| SRAM write | 同一 SRAM，read/write 分别查询 | 66.2387 pJ/access，2.069959375 pJ/byte |

保留 `ERT.yaml`、`ERT_summary.yaml`、CACTI 原始配置和输出、工具日志以及 `estimates.json`。两次独立构建的 ERT、ERT 摘要、CACTI 配置及原始输出和估计记录均逐字节一致。估计记录包含固定 revision、查询参数、Aladdin 原始行、位宽换算和 CACTI 读写原值。这个 SRAM 样例按满宽 32 B/access 换算。正式表使用各架构的代表性几何与 12 nm / 1 GHz 缩放。[代表性组件与缩放来源](representative-energy.md)

SRAM CIM 的交叉检查采用 DFP 系统评估 §4.2 的 7 nm 假设。按 36 TOPS/W 和每 MAC 两次运算折算约 0.05556 pJ/MAC，覆盖执行 MAC 时的权重阵列动态能耗。该文档未明确结果读出和权重编程的覆盖范围，也未给出从该点缩放到 12 nm / 1 GHz 的依据。[DFP 系统评估 §4.2](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/13a69e1d85785c55f7140283584cafcb12580928/docs/public/dfp_system_evaluation_20261111.md#L188)

## 4. 接入运行时并验收

默认启用整模 Decode 能耗汇总，覆盖整模和 `--backbone`。例如运行 `python tpu.py --model llama3_70b --mode timing`。计算报告的 `energy` 字段记录以下内容。

- `modeled_dynamic_energy_pj` 是所有已计费动作的请求总和，除以 `batch × decode_steps` 得到每处理 token 的能耗。按芯片、Decode 步、原始动作、计费边界和类别分列。流水重叠只影响耗时。
- `by_action` 保留原始组件、动作、口径和数量，以及换算后的计费数量、系数和来源。相对 `energy.profile` 所在目录解析 `derivation_ref`，可从转换记录追溯到原始估计。可用 `--coefficient-profile <path>` 或 Python 的 `energy_profile=` 参数替换同架构系数表。
- `average_modeled_dynamic_power` 使用仿真器实际时钟，将计算关键路径周期换算为秒，再用动态能耗除以该时间。该路径将跨片通信和外部 token 选择视为零耗时。无可用时钟或采用 `count` 模式时，该字段为 `null`。`coefficient_operating_point` 记录系数表的目标点，HBM2 和 CIM 阵列 MAC 保留各自源条件。
- `status: partial` 表示存在已执行但未计费的动作，例如缺少必要计数或系数，具体条目列在 `unavailable_actions`。所有报告均只覆盖建模的动态子集，`coverage_gaps` 记录跨片通信、漏电和未观察到的活动等缺口。

四架构 × 两模型均通过默认整模 `count` 和 `timing` 核验。每组能耗与展开后的动作审计对账，两种模式下的已计费动作和总量一致。CIM-TSP 分别计阵列 MAC、读出、编程、外围激活捕获和权重槽位切换，后两项分别使用寄存器读和 context 本地 SRAM 单 bank 读代理。回归覆盖共享 profile、单位转换、缺失计数和系数、来源追溯，以及替换系数对仿真执行的隔离。[CIM-TSP 代理口径](representative-energy.md#cim-tsp-激活捕获与权重槽位切换)

## 5. 交付模型切片的时延与能耗报告

通过一次 `timing` 仿真获得指定架构上指定模型切片的总周期、总时延和动态能耗，并能直接看出归一化、注意力和 FFN 等算子各占多少。

- [x] **仿真输入。** 四个架构入口均支持选择 LLaMA3-70B 或 DeepSeek-R1 的 Decode 切片。复用 `--model … --backbone --mode timing`，按 Issue #6 的现行预设使用 LLaMA 第 0–79 层和 DeepSeek 第 30–33 层。报告记录实际层范围、芯片放置、批大小、初始 KV 长度和 Decode 步数。
- [x] **切片总量。** 在同一份计算报告中输出本次请求的计算关键路径总周期、按实际仿真时钟换算的总时延，以及已建模动态能耗小计。注明单位、时钟和覆盖范围。沿用第四阶段的动态能耗计费边界，跨片通信时间暂按零处理。
- [x] **按模型算子拆分。** 至少分列归一化（两模型均为 RMSNorm）、注意力（GQA 或 MLA）、FFN（DeepSeek 的 MoE 包含路由、专家计算和合并）、残差及其他活动。每类给出关键路径周期、时延与占比，以及动态能耗与占比，并可追溯到执行节点。用本次选中方案的执行依赖归属关键路径时延，使各类贡献可加回总时延。能耗按芯片、层和 Decode 步的实际执行次数累加，包括并行执行的动作。每个执行节点在同一级汇总中只归入一个类别。
- [x] **端到端验收。** 提供可复现的运行命令，覆盖四种架构 × 两种模型切片。同一模型的四组用例使用相同的层范围和 Decode 请求。核对算子时延和能耗分别加回切片总量，并验证并行执行、复用 profile 及未计费动作的报告口径。批量详细报告写入 Git 忽略的 `results/issue5/`。

### 执行顺序

1. **统一报告总量字段。** 在两种模型的 `timing` 报告顶层增加 `critical_path_seconds`，用本次仿真的时钟换算 `critical_path_cycles`。默认分块和 `--auto-tile` 都输出所选方案的总周期和秒数，动态能耗总量沿用 `energy.modeled_dynamic_energy_pj`。
2. **标注执行节点的算子归属。** 构建模型执行图时为节点标记所属算子组。RMSNorm 的输入输出转换随归一化计入，注意力投影和 KV 活动归入 Attention，Dense FFN 和 MoE 归入 FFN。保留节点引用，以便核对同一类别下的多个执行阶段。
3. **生成算子级时延和能耗。** 调度回放时记录决定关键路径的前驱，包括同片资源占用和跨片依赖。沿选中路径将周期归到各算子组。能耗在动作合并前按节点计算小计，再按该节点在各芯片、层和 Decode 步的实际调用次数归集。报告同时给出周期、秒、pJ 及各自占比，并标明有未计费动作的算子组。
4. **验收八组切片。** 用四个架构入口分别对两个预设切片运行 `--backbone --mode timing`。逐组检查周期精确加回关键路径总周期、能耗在浮点容差内加回动态能耗总量，并用并行节点和共享 profile 的用例验证归属与计数。

### 报告字段与复现

- `critical_path_cycles` 和 `critical_path_seconds` 是本次请求的计算关键路径总周期和总时延。 `critical_path` 按执行顺序列出一条关键路径上的正周期节点，可用其中的芯片、调度节点和 profile 节点定位原始数据。等长路径按回放顺序选取一条。
- `by_operator` 包含每个已执行算子组的 `critical_path_cycles`、`critical_path_seconds`、`latency_fraction`、`modeled_dynamic_energy_pj`、`energy_fraction` 和 `energy_status`。占比用 0–1 表示。存在未计费动作的组标为 `partial`，能耗占比以已计费小计为分母。 `count` 模式保留算子能耗，算子时延字段为 `null`。
- `profiles.*.nodes[].operator_group` 记录算子归属。归一化组包括前后类型转换及 MLA 的 Q/KV RMSNorm。Attention 包含投影、RoPE、KV 更新、打分与输出路径。FFN 包含 Dense 或 MoE 的计算，MoE 最后的残差加法归入 Residual。

```powershell
python tpu.py --model llama3_70b --backbone --mode timing
python scripts/run_models.py --backbone --output-dir results/issue5/stage5
python -m unittest tests.models.test_backbone tests.models.test_software_tiles tests.models.test_energy
```

八组默认切片均通过 CLI 验收。关键路径周期逐组精确对账，算子能耗按节点动作和实际调用次数独立重算，与汇总在浮点容差内一致。接入前后的总周期、能耗、动作计数及通信清单一致。

## 系统能耗评估

`python scripts/run_models.py --system --backbone --output-dir results/issue5/system-energy` 对四种架构和两种模型的预设切片输出系统时延与能耗。去掉 `--backbone` 可运行整模。计算部分使用同一请求的计算报告，通信部分按 Issue #6 的物理回放计费。[Issue #6 合并记录](https://github.com/pku-pacific-lab-team/huawei_dfp/pull/10)

- DeepSeek 的四种架构都将每个 batch 项在同一计算单元上的 query heads 作为一个 GEMM 的 M 行，共享该项的 latent/position KV 装载。这应用于 content score、position score 和 PV。TPU 按 TensorCore 的 CMEM/VMEM 调度，Ascend 按 AI Core 的 L2/L1/L0 调度，TSP/CIM-TSP 按半片调度。各 batch 项的 KV、各 head 的专用投影权重及跨半片的部分和归约按各自数据计数。
- 对多步 LLaMA 请求，两种架构均保留活动与预取两套权重 bank。CIM 的剩余 context 平均分给同片各层，每层固定 `ffn.gate` 在各 Cluster domain 最先访问的 K/N tile。首步的 LW 填充这些槽，后续 step 可从驻留槽启动，其他 GEMM 的替换范围限定在未保留的槽。TSP 的两套 bank 用于活动和预取；如果同片层数超出 CIM 余量，当前规则无法为每层分配固定槽。报告的 `ffn.gate.weight_residency` 记录保留槽数、每域固定 tile 数和冷启动状态。

- `system.json` 的 `energy` 记录整次请求的芯片计算与通信小计、总 J、J/token 和平均建模功率。token 数为 `batch × decode_steps`，功率用本次系统时延归一化。缺少时延时仍可输出能耗小计，功率为 `null`。`summary.csv` 汇总同一组数值和覆盖状态。
- `energy.communication` 分列逐链路类型能耗、通信端点、转发存储和归约。端点按发送端读、接收端写各一次，归约按每次 INT32 ADD 读两个操作数和写一个结果。Ascend/TPU 采用 HBM、TSP/CIM-TSP 采用 MEM 作为端点和归约存储的代理。TSP/CIM-TSP 的每个中转点另计一次 MEM 写和读，归约计算复用 Vector/VXM 系数。存储和归约使用仓库冻结的架构系数，按有效载荷计费。`action_counts.energy_joules` 对应通信小计。
- 系统能耗与 `actions.jsonl` 中的同一次回放及其时延对应。DeepSeek 的路由场景统计继续提供时延。`partial` 表示小计仅覆盖已计费动作，例如遇到 TPU 绕回及跨 cube ICI、Ascend 多 leaf RoCE 路径，或旧输入缺少芯片能耗。逐链路类型保留未覆盖载荷。建模范围包括按线速摊销的光模块常开功耗。其余静态、空闲及未观测的硬件开销沿用原模型的覆盖边界。

### 链路系数

Ascend HCCS 和 TPU v4 单 cube 内的电 ICI 共用 **3.2 pJ/bit** 文献代理值，保留来源的 16 nm、25 Gb/s NRZ 和 47 dB 信道损耗条件。按逐跳有效载荷字节乘 8，等效 **25.6 pJ/载荷 byte·hop**。每跳已含一端发送和另一端接收。[互联能耗参数](../../configs/energy/interconnect.json)

- Ascend 组间 PCIe 取 **5.6 pJ/bit**，即 **44.8 pJ/载荷 byte·hop**。用 16 Gb/s 发射端的 1.93 pJ/bit 和接收端的 3.7 pJ/bit 合成一跳的收发能耗。[TX 实测](https://doi.org/10.3390/electronics10010068) · [RX 实测](https://doi.org/10.1109/JSSC.2014.2344008)
- Ascend 单 leaf 的 RoCE 路径取 **6.0 pJ/bit 每跳**，即 **48 pJ/载荷 byte·hop**。以 Perlmutter 实测的 4.1 pJ/bit 代理各通信端点，再加一次 3.9 pJ/bit 的单交换机路径成本，按 NPU → leaf → NPU 两跳分摊。该代理覆盖动态开销，常开功耗另列。[Perlmutter 实测，图 6 与表 III](https://escholarship.org/uc/item/67z0d2wn)
- TSP 和 CIM-TSP 的架内电链路 `local`（同节点）和 `node`（同架跨节点）均取 **3.2 pJ/帧 bit·hop**，即 **25.6 pJ/帧 byte·hop**。每跳计一端发送和一端接收，使用 `actions.jsonl` 的逐跳 `frame_bytes`。[25 Gb/s NRZ 收发器实测](https://doi.org/10.23919/VLSITECHNOLOGYANDCIR65189.2025.11075116)
- TSP 和 CIM-TSP 的跨架 `rack` 链路取 **35 pJ/帧 bit·hop**，即 **280 pJ/帧 byte·hop**。Cisco 100G AOC 规格为每端 3.5 W，两端 7 W 按双向额定带宽 200 Gb/s 摊销。该值包含光模块常开功耗，计数取 `actions.jsonl` 中 `medium="rack"` 的逐跳 `frame_bytes`，保留 C2C 帧开销和短尾补齐。[Cisco 100G AOC 规格，表 3](https://www.cisco.com/c/en/us/products/collateral/interfaces-modules/transceiver-modules/datasheet-c78-736282.html)
