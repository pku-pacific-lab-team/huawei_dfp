# 验证记录与历史归档

Issue #2、#3、#4、#6 分别维护专项验收。全仓库单元测试使用 `python -m unittest discover -s tests -t . -v`。

| 范围 | 入口 | 结果及通过字段 |
| --- | --- | --- |
| Issue #2 原生模型 | `python scripts/verify_issue2.py` | [issue2/run/acceptance.json](issue2/run/acceptance.json)：`local_acceptance_passed` 与 A1—A5 |
| Issue #3 算子交付 | `python scripts/verify_issue3.py --require-complete` | 运行后查看 `issue3/run/acceptance.json`：`implemented_scope_passed` 表示登记范围通过；`full_issue_complete` 另核对原始验收映射、23 个模型块、内部待办及快照，仅表示本地粗粒度算子交付 |
| [Issue #4 整模 Decode](issue4/README.md) | `python scripts/verify_issue4.py` | `results/issue4/acceptance/acceptance.json` 核对模型单测、八组整模用例、四组放置对齐与源码快照，全部通过时 `status=passed` |
| [Issue #6 系统互联](../ARCHITECTURE.md#system-interconnect) | `python scripts/verify_issue6.py --scope backbone` 或 `python scripts/verify_issue6.py --scope full` | 每个范围独立生成并验收 8 案。查看 `results/issue6/<scope>/<run_id>/acceptance.json` 的 `passed`、`cases`、`unit_tests` 和 `native_single_chip_tests`。 |

四种架构的单序列 Decode 对照覆盖 LLaMA 和 DeepSeek 的整模与 backbone，逐项比较片内带宽、片间带宽、矩阵及向量服务能力。[基线、配对降幅与复现方法](issue6/decode-coverage.md)

TPU 联合搜索的专项复测记录了 LLaMA 单序列的含网时延、DeepSeek 整模与 backbone 的 16 条配对轨迹，以及固定 FFN 分块的 K128 供数实验。[单序列与逐路由结果](issue6/tpu-joint-decode.md)

Issue #6 验收按定向链路核对载荷、时序和资源互斥，按事件核对 INT32 加法和端点收发字节。两种 TSP 还逐案比较基线路由的拓扑、放置、逻辑事件、逐包路由和链路流量。DeepSeek 的四类合成情景各有四个种子。验收按种子重建专家选择，重新运行对应的片内计算、网络回放与容量检查，逐条比对专家轨迹、参考跨架字节、命中物理组数和每步时延，然后重算各情景统计。绘图时还逐种子核对所有架构使用相同轨迹，且 backbone 对应层与整模一致。

对于生成或导入的配对报告，系统入口用请求、分片和逐片算子记录重建通信事件，核对张量形状、数据类型、专家路由、源片与目标片。正式验收核对输入报告、网络配置、逻辑事件和逐跳账本的哈希，还从计算 DAG 重新执行基线路由，逐条比对动作账本，并核对每步完成时刻、整模时延及吞吐量。Ascend 和 TPU 按每片的发送、接收方向分别累加并发速率，核对配置上限。四种架构均按逻辑片号复算容量峰值，核对物理槽位、容量上限和汇总利用率。将本轮 Ascend LLaMA backbone 的第 0 片峰值单独改为 32,000,000,001 B，复验在 rank 0、slot 0 拒绝该记录。两种 TSP 还逐半片核对 SRAM 峰值，并按物理槽位核对端点缓冲窗口和中转暂存。缺少链路时序参数时，两种 TSP 的逐案结果标记为 `missing_parameters`，可行片数上界和已证明的最少片数均为空。

绘图按同一源码指纹配对两个范围。Issue #6 源码指纹将 Python 与 JSON 源文件的 CRLF 统一为 LF，并按相对路径排序。输入报告、逐跳账本和已验收的 `system.json` 按原始文件字节校验。目录中有验收报告时，绘图还会核对运行目录、范围和通过状态。直接运行 `--system` 生成的完整矩阵也可以绘图，正式验收状态以 `acceptance.json` 为准。

复核三张图时，从默认生成的 DeepSeek 案例的 `system.json` 读取 `route_scenarios`。回放柱高取 16 条合成轨迹每步系统时延的等权平均，外推柱高取 backbone 均值乘以 61/4。LLaMA 使用单次回放值，外推倍率为 80/80。逐情景、逐种子的配对结果见 `results/issue6/route_scenario_comparison.json`。

<a id="issue6-reference-results"></a>

本轮自动分块的模拟器指纹为 `4f419fbaf0ca`。LLaMA3-70B 整模按 Ascend / TPU / 原生 TSP / TSP-CIM 顺序为 **117.824 / 106.679 / 4.204 / 3.993 ms/步**，分别使用 3 / 3 / 330 / 330 片。DeepSeek-R1 的 16 条轨迹等权均值为 **2,652.082 / 2,828.872 / 47.394 / 40.929 ms/步**，分别使用 22 / 20 / 3,173 / 3,173 片。在这些部署上，LLaMA 的 Ascend 和 TPU 时延分别是原生 TSP 的 28.03 和 25.38 倍。各架构使用的片数、分片、本地算子调度和网络均参与了该比值。与 `ff722a2096d7` 上次自动分块验收逐案比较，本轮 16 案的请求、分层、物理映射、拓扑及逻辑通信事件哈希均相同，DeepSeek 各种子对应的专家轨迹也相同。[四架构配对结果](issue6/decode-coverage.md#自动分块基线)

**历史固定分块系统时延的可复算样例（毫秒/Decode 步）。** 本表对应模拟器指纹 `d7941816b5b7` 开头的两次运行，backbone 为 `20261202T200450Z-c9fcbe89`，整模为 `20261202T200451Z-ad0870be`。LLaMA 取基线路由，DeepSeek 取 16 条合成轨迹等权平均，三个历史对照图均使用当次运行的分块配置。两个范围都用 batch 1 和两步 Decode，所有时延的状态均为 `assumed`。其他版本或请求请读取相应运行目录。

| 模型和范围 | Ascend 910 | TPU v4 | TSP | TSP-CIM |
| --- | ---: | ---: | ---: | ---: |
| LLaMA3-70B 整模 | 256.052 | 530.606 | 7.104 | 4.470 |
| LLaMA3-70B backbone | 254.376 | 524.201 | 7.109 | 4.447 |
| DeepSeek-R1 整模 | 2,677.569 | 7,870.120 | 87.838 | 47.027 |
| DeepSeek-R1 四层 backbone | 177.590 | 523.827 | 5.717 | 3.105 |

原生 TSP 的 LLaMA 整模用 330 片，backbone 用 320 片。首尾层改用 TP9 后，基线计算关键路径从 5,236.978 降至 5,195.467 µs/步，系统回放增加的时间从 1,871.545 升至 1,908.946 µs/步。两项相加，整模比 backbone 略低约 4.11 µs/步。两者的活跃片数和映射见各自的 `system.json`。

**PR #10 的同放置对照。** 以下为相对于 `9057f0f` 的第一批片内修改。LLaMA 整模以 3 片分别执行 27、27、26 层，各层 TP1，初始 KV 长度 4,096。DeepSeek TPU 使用原 20 片和初始 KV 长度 131,072。各项均固定 batch 1、两步 Decode、rank 到物理槽的映射和网络配置，时延含网络回放。DeepSeek 按原 16 条路由逐条配对并取等权平均。

| 整模与实验条件 | ms/步 |
| --- | ---: |
| Ascend LLaMA，原按通道切 K / 按本片共享 KV 分组 | 256.052 / 125.633 |
| TPU LLaMA，默认 / 仅 FFN 三个 GEMM 搜索 / 全部 GEMM 搜索 / 完整 `--auto-tile` | 530.606 / 311.434 / 210.152 / 209.771 |
| TPU DeepSeek，默认 / 完整 `--auto-tile` | 7,870.120 / 3,811.927 |

Ascend 首步有效长度为 4,097。按每层计，QK、部分和归约及 PV 的 HBM 读写从 1,179.672 降至 11.153 MB，包含追加、缩放、softmax、类型转换和布局搬运的 `kv.append` 至 `context` 区间从 1,188.370 降至 23.919 MB。含前置 RMSNorm、Q/K/V 和输出投影、残差的整个 attention 子层从 1,982,052 降至 351,819 个周期。TPU 的 gate 每核有效 tile 从 `(1,128,256)` 变为 `(1,2048,512)`，分别为 3,584 和 112 个 wave。两个候选均使用双输入缓冲和同一流水计时公式。以上为模拟器估计。

在本次自动分块复验中，Ascend LLaMA 首步有效长度为 4,097。第 40 层的 QK 与 PV 分别消费 4,195,328 B 不重复 KV，合计 HBM 读 10,616,832 B、写 2,170,880 B。各 QK 输出在本核完成，省去了跨核 INT32 部分和归约。把打包、softmax 和布局还原纳入 `kv.append` 至 `context` 的区间后，读为 19,148,288 B、写为 8,850,496 B。整层从 `attention_norm.to_fp32` 至 `attention.residual` 共 298,338 拍。整模首步片内 HBM 共读 75.458 GB、写 1.165 GB（十进制）。这些数可从正式整模矩阵的 `inputs/ascend_llama3_70b_timing_auto_tile.json` 复算，按每片每步实际引用的 profile 累计节点动作，block 按该片层数重复，并计入带阶段前缀的 HBM 读写项。

第一批 TPU 对照使用逐 wave 填排规则 `execution.rules.fill_drain=rows_plus_columns_minus_two`。表中 Ascend 的 125.633 ms/步对应第一批按本片 KV 分组的实现。引入 KV 组间与组内并行后，以源码指纹 `b6a091fb742b` 运行 `python scripts/run_models.py --system --arch ascend --model llama3_70b`，默认分块的结果为 **121.386 ms/步**。[分组映射和搜索字段](issue4/README.md#整模软件分块搜索)

**PR #10 的 TPU 跨 K 计时对照。** 参考配置采用 `once_per_single_wave_output`。同一个输出块每个 K 段所需的输出子块能同时映射到同一组 MXU 时，假设首个 K 段承担一次完整填充和排空，后续 K 段均免收这笔固定开销。遇到下一组输出重新收费。一个输出块需要多个 wave 时仍逐 wave 收费。两个规则按相同方式调度 VMEM 部分和读写、操作数到达等待和结果导出。这里的免收幅度属于模拟器假设，尚无 TPU v4 指令级实测校准。

LLaMA FFN gate 每个 TensorCore 的 `(M,K,N)=(1,8192,14336)`，固定有效 tile 为 `(1,2048,512)`。每个输出块的 512 列分给 4 个 MXU，一次 wave 即可覆盖。共有 28 个输出块，每块 4 个 K 段，所以执行 112 个 wave，有 `28 × (4−1) = 84` 处可复用。每处免收 `128+128−2 = 254` 拍，填排服务从 28,448 降到 7,112 拍。计算缩短后，CMEM 外层预取可隐藏的时间从 86,112 降到 81,540 拍。计入这 4,572 拍差值，gate 总周期从 545,316 降到 528,552，净省 16,764 拍。单算子对账可运行 `python -m unittest tests.tpu.test_count.TPUTimingTest.test_single_wave_k_boundary_allowance_and_legacy_gate`。

下表固定第一批完整搜索为每个节点选出的 tile，只切换填排规则。两侧使用相同请求、层分配和网络。逐节点核对动作计数、私有存储流量和容量，逐次回放核对通信事件与 rank 到物理槽映射。时延含网络。

| TPU 整模 | 活跃片数 | 逐 wave 填排（ms/步） | 单 wave 输出跨 K 共用一次填排（ms/步） | 时延降幅 |
| --- | ---: | ---: | ---: | ---: |
| LLaMA3-70B | 3 | 209.771 | 201.728 | 3.83% |
| DeepSeek-R1，原 16 条路由等权平均 | 20 | 3,811.927 | 3,689.187 | 3.22% |

在此次跨 K 计时对照中，冻结旧 tile 得到 201.728 ms/步，重新搜索 tile 得到 197.436 ms/步。引入按序列和本地 KV 头分组的 TPU attention 调度后，以源码指纹 `b6a091fb742b` 运行 `python scripts/run_models.py --system --arch tpu --model llama3_70b --auto-tile`，batch 1 的结果为 **157.016 ms/步**。[单请求性能对照](../README.md#llama-single-request)

最终联合选块在 gate/up 采用 K256、N512、CMEM bypass。gate 的 28 个输出块各执行 32 段 K，共 896 个 wave。其中 868 个位于同一输出块的后续 K 段。固定全部节点的最终分块，逐 wave 收费时 gate 为 582,624 拍，后续单 wave K 段免收时为 362,152 拍。三片 LLaMA 两步含网均值分别为 **161.152** 和 **106.679 ms/步**。在逐 wave 规则下重新联合选块为 **120.229 ms/步**。三个数的物理映射、网络事件和逻辑工作量一致。两种规则都保留跨 K 的 INT32 部分和写回与重读，当前的填排免收费仍是待标定假设。[生成与复核](issue6/tpu-k128-verification.md#复核入口)

<a id="native-tsp-gate"></a>

**PR #10 的原生 TSP 与 TSP-CIM 时序对照。** 原生 GEMM 的 `LW` 将权重装入备用寄存器组，`IW_BUFFER` 选择已装好的组。一次切换的额外权重载荷为零。默认配置中，IW 在链首占一拍，19 拍后到达链尾。[寄存器组切换及可见时刻](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/e616e45fd487ef0c07ff4f061c75280279359bd7/docs/hardware/microarchitecture/mxm_microarchitecture.md#L530-L559)

下表在同一半片上运行独立的 LLaMA FFN gate，INT8，`M=1,K=8192,N=3584`，两侧均从冷状态开始、在本地 MEM 写出 INT32。两侧有效工作均为 29,360,128 MAC，权重读取 29,360,128 B、激活读取 49,152 B、旧部分和读取 358,400 B、部分和及最终结果共写入 372,736 B。MEM 读、写各为 14,080 B/拍，每方向 stream 上限为 10,240 B/拍。

| 半片 gate，单位为拍 | 原生，历史逐块载荷收费 | 原生，历史串行 IW | 原生，当前滚动 IW | TSP-CIM |
| --- | ---: | ---: | ---: | ---: |
| 等待 LW | 326 | 326 | 20 | 2,697 |
| 独立计入的 IW | 5,832 | 2,964 | 156 | 已计入行流水 |
| 行流水服务窗口 | 3,888 | 3,888 | 3,888 | 946 |
| 输出依赖导致的发射等待 | — | — | 0 | — |
| 最后发射窗口结束至本地 MEM 写入 | — | — | 35 | 已计入行流水 |
| 合计 | 10,046 | 7,178 | **4,099** | **3,643** |

最后一块在第 4,038 拍发出 IW，4,039 拍发出 ACC，4,059 拍链尾结果就绪。按默认分配，结果经收集服务 1 拍、到 VXM 21 拍、对齐旧部分和的传输服务 1 拍、西向 INT32 输出 4 拍、返回最远 MEM quad 12 拍、写入服务 1 拍，在第 4,099 拍完成。上表 35 拍从第 4,064 拍的发射窗口末端起算。模型显式检查同一输出跨 K 的先写后读依赖以及按序写服务。本例独立 N 块之间的间隔足以覆盖这些约束。[路由公式、时刻字段和验证边界](../ARCHITECTURE.md#tsp-weight-prefetch)

原生共有 156 个换权 tile。首块在第 21 拍发出 ACC、第 61 拍写回；第二块在第 45 拍已发出 ACC。逐块检查，155 个相邻边界都在前块写完前发出了下一块 ACC。CIM 将相同的 K/N 任务排成 19 个满 8 域的 wave 和 1 个 4 域的尾 wave。

跨 K 依赖可用较小输出宽度单独复核。取 `M=1,K=8192,N=641`，保持相同分块、MAC 和流量计数。默认 `KNM` 轮流处理两个 N 块，`output_interlock=0`。改为 `NKM` 后相邻 K 段访问同一输出，`output_interlock=288`。报告中每行的旧部分和读取时刻均落在前段对应写回之后或恰好在该时刻。[依赖回归](../tests/tsp/test_weight_prefetch.py)

- **命令传播与下一次 ACC 的依赖。** 原生按本地 IW、ACC 的到达次序切换，同一块结果继续传播时，链首可以发射独立块。CIM 当前按整 wave 计一次 1 拍切换、统一排空。两套实现都缺少完整物理阵列的逐槽核验。[原生发射约束](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/e616e45fd487ef0c07ff4f061c75280279359bd7/docs/hardware/microarchitecture/lpu_isa_encoding.md#L839-L853) · [CIM §3.5](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/docs/legacy/patent-idea-review.md#L638-L674)
- **LW 装载、就绪与尾块。** 原生按剩余带宽传有效载荷，CIM 按 wordline 和 Core 对扫描，空槽也占时。冷启动 `1×320×640` 两侧同读 204,800 B，原生 LW 为 20 拍、总计 61 拍，CIM 单域 LW 为 160 拍、总计 199 拍。扩到 `1×320×5120`，CIM 八域同时使用这 160 拍，原生/CIM 总计 229/202 拍。满扫描的 160 拍有设计依据，部分域能否提前就绪、原生尾块如何满足备用寄存器组完整性仍需细化。gate 的 156 个 tile 中有 31 个 K 或 N 尾块。CIM 单独关闭后台 LW，gate 从 3,643 增至 4,146 拍。[LW 扫描与等算力设计](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/docs/legacy/patent-idea-review.md#L382-L401)
- **行流水和结果通路。** 原生按 tile 计首行、MXM 结果输出及 MEM/VXM 写回；CIM 将多个域的首行合并到 wave，并按分布式 writer 槽位估算并发。原生将结果和写回分别占用反向和正向 stream，按 320 B 向量取整；CIM 将部分和读取记入输入方向，INT32 writer 按 16 B 取整。gate 的写回 stream 为 374,400/372,736 B。MEM 实际写入字节相同，链路方向、writer 槽位并发和 collector 占用需要按同一物理边界核对。将 M 从 1 增至 64、320，原生/CIM 总周期依次为 4,099/3,643、13,927/11,186、53,863/52,146。

逐 wordline 回放区分占用端口的拍数、扫描经过的拍数和流水实际等待。对同一个 gate，原生 LW 服务 3,019 拍，暴露 20 拍。CIM 的 LW 扫描共 3,607 拍，其中实际传输 3,591 拍，暴露 2,697 拍。单域冷加载扫描 160 拍，实际传输占 48 拍，最后一个参与的 Core 在第 153 拍就绪。八域冷加载时两侧 Plane 上各 Cluster 依次于 153、155、158、160 拍就绪。连续两个满 wave 时，第二次扫描从 160 至 341 拍，前一 wave 在 202 拍结束，仍需等待 139 拍。账本按 wave 保存每个参与编程的 Core 和 Cluster 的就绪时刻，以及旧 wave 释放和新 wave 启动时刻。固定本次 LW 和旧 wave 的时刻，gate 的 20 个 wave 中，首个就绪 Cluster 均比统一启动点早 7 拍，且此时旧 wave 已排空。这 7 拍是同一份账本内的就绪差。当前模型在 wave 级执行切换。要计算滚动切换的整模收益，需确定每个 Core 的旧 ACC 排空与新 ACC 发射时刻，再回放共享端口和网络。运行 `python validation/issue6/verify_cim_context.py --output results/issue6/ffn-review/cim-context.json` 即可复核。[CIM 回放入口](issue6/verify_cim_context.py)

CIM 设计稿 §5.2 的 INT8 FFN 在 M=1 时给出原生 7,384、CIM 7,414 拍（0.996×）。它使用整片、`H=4096`、FFN 宽 12,288，联合编排 gate/up，允许 down 的 LW 提前，把 LW、ACC 和写回作为三段流水。上表比较同形状的独立半片 gate。以下整模数字来自采用逐块 19 拍 IW 的历史版本。LLaMA3-70B 原 330 片整模、batch 1、初始 KV 4,096、两步 Decode 含网络回放，原生从 7.104 降到 **6.109 ms/步**，CIM 为 **4.470 ms/步**。两次回放核对了分层与 rank 到物理槽的映射。[设计稿的 FFN 实验条件与结果](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/docs/legacy/patent-idea-review.md#L738-L775)

用设计稿同一提交的 `latency_model.py` 重放其整片 Qwen3-8B FFN，复现上述 7,384/7,414 拍。两侧 LW 服务同为 7,374 拍。原脚本在 `compute_end` 释放计算资源，结果继续传播、写回，时序中没有独立的每 tile 19 拍 IW。保持同一 FFN 和全部参数，只将两侧计算资源的释放点改为 `write_end`，M=1 变为 **9,050/7,441 拍**。原生 416 个 tile 受到写回屏障的影响大于 CIM 的 51 个 wave。这个单变量对照量出结果写回与下一任务启动能否重叠的影响，适用范围是设计稿脚本。[设计稿调度源码](https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/7383ae43cefcddc04d01c189794356ca62eb7101/tools/qwen3_ffn_cim_eval/latency_model.py#L289-L351)

同一历史版本的 DeepSeek-R1 两侧均沿用原 3,173 片，初始 KV 131,072、两步 Decode。逐条配对原 16 条专家轨迹，含网络时延等权平均，原生从 87.838 降到 **72.312 ms/步**，CIM 为 **47.027 ms/步**，原生/CIM 为 **1.538×**。两种模型的四案共用源码指纹 `407bad3d20d0` 开头的版本。已与修改前分别核对请求、分层和物理槽位，DeepSeek 另核对种子、专家轨迹和参考跨架字节。

可将 `{"gemm":{"M":1,"K":8192,"N":3584},"data_format":"INT8"}` 保存为 `gate.json`，分别运行 `python tsp.py --workload gate.json --mode timing` 和 `python tsp_cim.py --workload gate.json --mode timing`，核对 `timing.elapsed_cycles.by_stage`。整模使用 `python scripts/run_models.py --system --arch tsp`，另一次指定 `--arch tsp_cim`。

整模与 backbone 验收均要求实际放置达到已证明的最少片数，结果同时写入 `cases["<架构>/<模型>"].minimum_active_chips` 和 `summary.csv`。两种 TSP 在这两个范围内都从原生半片容量重新生成分段证明，逐项核对证书中的张量并行容量约束和前缀下界。重新验收已有矩阵可用 `python scripts/verify_issue6.py --scope <full 或 backbone> --run-dir <对应运行目录>`。脚本核对源码指纹并重跑单测，更新该目录的 `acceptance.json` 和 `verification/`。外部输入对可用于仿真，正式验收要求同一工作树生成的输入。

批量入口 `scripts/run_all.ps1 -Scope all` 运行 Issue #2 和 #3 的日常仿真与专项验收，再运行 `tests/models/` 和 `tests/system/`，核对全仓库单测覆盖。Issue #4 和 #6 的矩阵由表中各自的专项命令生成。批量总结写入 `results/run_all_<范围>.json`，原始日志位于 `results/run_all/<范围>/`。批量入口退出码 0 表示所选范围通过，1 表示失败，2 表示 Issue #2 本地审阅证据需对齐。

Issue #3 的具体范围、来源和剩余缺口见[验证说明](issue3/README.md)及[覆盖清单](issue3/scope.json)。当前清单的 23 个模型块均为 implemented，Issue #3 内部待办为空；实际完成结论仍须由对应版本的验收生成，不代表 GitHub 已关闭、完整模型拼装或整片执行完成。Issue #2、#3 的验收脚本都保存文本规范化的文件快照；判断结果时核对其范围和 `snapshot_unchanged_during_run`，历史通过状态不能直接沿用。

[issue2/review.json](issue2/review.json) 保存原生模型来源和迁移说明的语义审阅依据。自动测试不会更新该审阅快照，原生或共享文件变化后，A1/A5 可能显示 `needs_review`；Issue #3 专属文件不进入该判据。Issue #3 不读取这份审阅记录或将其状态作为自己的通过条件。

PR #7 已由师兄（Bwoah-Kimi）审查并合入 main，修复提交为 `d49d258`，合并提交为 `7c84187`。[审阅状态标注](issue2/review_context.json)记录 PR、提交及适用范围；Issue #2 验证和统一运行报告会附带 `review_context`，它只解释状态，不参与通过判定。后续不要因旧快照的 `needs_review` 重复提示“还在等待师兄审阅 PR #7”；本地证据维护、新问题和后续 Issue #3 改动分别处理。

| 位置 | 用途与保留规则 |
|---|---|
| `issue2/run/` | Issue #2 默认验收输出；只由其脚本生成和覆盖 |
| `issue2/review.json` | 审阅依据，持续保留；完成实际审阅后才能更新 |
| `issue2/review_context.json` | 已合入 PR 的审阅事实与范围说明；不自动续签 A1/A5 |
| `issue3/run/` | Issue #3 默认验证输出；由验收脚本生成和覆盖，不纳入 Git 跟踪 |
| `issue3/baselines/` | 固定回归基线；保留在 Git 中，验收脚本不覆盖 |
| `issue3/scope.json` / `issue3/README.md` | 已实现范围、测试/CLI 映射和剩余缺口；作为源码维护 |
| [issue4/README.md](issue4/README.md) | 整模实现、四个里程碑、默认放置、验收口径及源码版本字段 |
| [issue5/README.md](issue5/README.md) | 能耗模型工作计划：整模动作覆盖、计费边界、离线系数及多芯片接口 |
| `../results/issue4/acceptance/` | Issue #4 专项脚本生成的计算、通信和验收报告，可从对应工程版本重新生成 |
| `../results/issue6/<scope>/<run_id>/` | 每次系统回放使用独立目录保存输入、单案报告、逐跳账本和矩阵汇总。运行专项验收后，同目录增加验收结果与测试日志。 |
| [archive/2026-11-18-cleanup/](archive/2026-11-18-cleanup/README.md) | 本次清理前的验证材料、迁移基线、旧源码备份和一次性脚本；原路径保存在压缩包内 |
| `../results/` | 可再生输出。顶层仿真报告可用 `scripts/clear_results.ps1` 清理 |
| `../tmp/` | 临时工作目录；需要保留的基线必须随验证材料一起归档，不能只记录一个被 Git 忽略的路径 |

以后需要保留历史验收时，将原始输出及依赖的基线一并归档，记录原路径、文件哈希、对应版本和当时的验收状态，再更新对应 Issue 的输出。同一 Issue 避免并列维护多个声称代表当前状态的 `run/` 目录。临时实验可使用 `--output-dir results/<实验名>`。Issue #2 和 #3 的验收脚本各自保护对方的证据树，Issue #4 同时保护这两棵证据树。

硬件规格归档另见 [configs/archive/](../configs/archive/README.md)。原生参数来源使用[硬件台账](../calibration/parameter_source_audit.json)，Issue #3 新增执行策略使用[执行参数台账](../calibration/operator_execution_audit.json)；这些都不属于生成文件的清理范围。

Issue #3 普通回归不带 `--require-complete`；正式交付必须带该选项并满足 `full_issue_complete=true`，否则退出 1。批量入口使用 `--require-complete` / `-RequireComplete`，仅约束 Issue #3，汇总中记录验收模式。生成目录 `validation/issue3/run/` 保持 Git 忽略。
