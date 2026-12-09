# Issue #4 · 单片负载与张量并行

## 实现与验收入口

[Issue #4](https://github.com/pku-pacific-lab-team/huawei_dfp/issues/4) 验收 Decode 计算图、逐片容量和片内动作。它按单请求回放计算关键路径，计入显式布局转换的存储服务，片内额外路由、跨片传输和外部选词的服务时间取零。Issue #6 读取相同格式的计算图与逻辑通信清单，按系统放置、物理布线和资源争用计算含通信的时延。外部选词仍在两者的计时范围之外。[Issue #6 放置与时延口径](../../ARCHITECTURE.md#system-interconnect)

**片内数据交接假设。** 相邻算子可以按各自的计算分工重新分配中间张量。同一物理片内，模型按逻辑索引交接，额外互联路由周期取零。LLaMA GQA 中显式物化的布局转换计入源、目标、MEM 或 HBM 两端读写；两种 TSP 另记录跨半片有效载荷及端点 stream 服务。其他逻辑视图交接沿用零额外缓冲的假设。各阶段按实际参与单元计时，常驻权重、KV 和临时工作区按所属存储检查容量。

| 原始要求 | 实现与核对方式 |
| --- | --- |
| 两份可追溯的模型配置，可设正整数 batch、初始 KV 长度和 Decode 步数 | [配置加载与请求校验](../../src/models/config.py) 校验上游 Git blob、正整数参数和上下文上限。 |
| 生成 Decoder 层与整模依赖 | [LLaMA](../../src/models/llama_model.py) 组装 80 层 GQA。[DeepSeek-R1](../../src/models/deepseek_model.py) 组装 61 层 MLA，前 3 层使用 Dense FFN，后 58 层执行 MoE。 |
| 按片核算存储、动作和局部时间，拒绝超容量放置 | [逐片计算图](../../src/models/block_graph.py) 核算常驻权重、KV、活跃张量、工作区和后端私有存储。[模型测试](../../tests/models/) 包含小形状手算、容量边界及专家路由用例。 |
| 四架构公开入口可复现 | [专项脚本](../../scripts/verify_issue4.py) 从四个入口分别运行两个模型，核对默认放置、两步 Decode、容量拒绝、通信依赖及固定请求下的软件分块搜索。 |

在项目根目录运行 `python scripts/verify_issue4.py`。默认汇总为 `results/issue4/acceptance/acceptance.json`。`status` 为 `passed` 表示模型测试、八组整模用例、四组放置对齐以及运行前后的源码快照检查均通过。`run_all --scope all` 包含模型单测，八组整模用例由专项脚本单独运行。

**如何对齐版本。** `source_version.git_commit` 记录启动时的工程 HEAD，`git_dirty` 记录当时工作树是否有待提交变更。在源码导出目录也可运行，缺少的 Git 信息用 `null` 表示。`source_version.files` 按相对路径列出四个入口、工程源码、脚本、模型单测以及参考配置的 SHA-256，计算前统一文本换行。`source_version.sha256` 标识整份文件清单，`snapshot_unchanged_during_run` 比较验收前后的清单。有本地修改时，可据此定位同一提交上实际参与验收的文件版本。

## 主体层仿真

四个架构入口都支持 `--backbone`。每步开始时，首段的各注意力片已有一个 `[1, hidden_size]` 的 INT8 隐藏状态。最后一段输出同形状的隐藏状态。下一步在上一步结束后接收新的外部输入，各层沿用自己的 KV。该模式省去 Embedding、最终 RMSNorm、词表投影和选词，保留每一层内部的归一化、注意力输出投影和 FFN。

```powershell
python tsp.py --model llama3_70b --backbone
python tsp.py --model deepseek_r1 --backbone
```

下表记录历史固定分块下两步 Decode 合计的计算关键路径周期。用当前入口复核固定分块时需显式指定 `--no-auto-tile`。LLaMA 列按源码指纹 `b6a091fb742b` 复核，覆盖全部 80 个 Decoder 层。Ascend 和 TPU 的三片依次负责第 0–26、27–53、54–79 层。两种 TSP 上每层独占 4 片，共 320 片。DeepSeek 取原模型第 30–33 层，在 Ascend 和 TPU 上每片放两层，在两种 TSP 上每层独占连续的 54 片。

| 架构 | LLaMA 片数 | LLaMA 80 层计算周期 | DeepSeek 片数 | DeepSeek 4 层计算周期 |
| --- | ---: | ---: | ---: | ---: |
| Ascend | 3 | 239,418,640 | 2 | 355,179,072 |
| TPU | 3 | 424,163,680 | 2 | 1,100,036,096 |
| TSP | 320 | 3,751,840 | 216 | 9,533,856 |
| CIM-TSP | 320 | 3,277,920 | 216 | 4,803,816 |

上表的历史 216 片配置中，每段的前 4 片各负责 32 个注意力头，首片负责路由和合并。其余 50 片依次分为 16/8/8/8/8/1/1 七个专家组，按配额交错分配 83/41/41/41/41/5/4 个路由专家。第七组另持有共享专家。每个专家的 FFN 中间维在所属组内分片。此布局与 Issue #6 的紧凑整模在相同层的布局一致。Ascend 和 TPU 的 backbone 上每层的全部专家都在该层所在片。

默认请求下，DeepSeek 四层每步共激活 32 个路由专家实例和 4 个共享专家实例，逻辑 KV 追加量为 2,304 B。当前 TSP 和 CIM-TSP 的四层默认配置共 256 片。每层前 8 片各负责 16 个注意力头，其余 56 片按 7 组均分，每组 8 片。路由专家按编号轮流分配给各组，第七组另持共享专家。每层有 8 份压缩 KV，四层每步实际追加 18,432 B。通信清单记录注意力归约、专家组内归约、专家分派与返回以及段间传输。跨片传输耗时按零处理。

计算和通信报告的默认文件名均含 `_backbone_`，`model_scope` 为 `backbone`。计算报告的 `critical_path_cycles` 给出 timing 模式下所选方案的总周期。`--mode count`、`--auto-tile`、`--plan` 和 DeepSeek 的 `--routing` 沿用整模入口。自定义放置按原始层号连续覆盖半开区间，LLaMA 为 `[0, 80)`，DeepSeek 为 `[30, 34)`。路由覆盖项也使用原始层号。省略放置参数时使用上述默认配置；显式并行度参数调用均匀分片生成器。需要自定义混合专家 TP 时使用 `--plan`。运行 `python -m unittest tests.models.test_backbone` 可核对输入输出边界、专家归属、KV 和路由计数。

## 里程碑四 · DeepSeek-R1 的 MLA 与专家并行

以下命令在项目根目录运行。四个架构入口默认 batch=1，可用 `--batch` 设置批大小，默认执行两步 Decode。`--sequence-length` 表示首步追加前已有的 KV 长度。LLaMA3-70B 默认取 4,096，两步的有效长度为 4,097 和 4,098。DeepSeek-R1 默认取 131,072（128k），两步的有效长度为 131,073 和 131,074，低于固定配置的 163,840 上限。计算报告和通信清单默认保存到 `results/issue4/`，可用 `--output` 和 `--communication-output` 指定路径。

```powershell
python ascend.py --model deepseek_r1
python tpu.py --model deepseek_r1 --routing concentrated
python tsp.py --model deepseek_r1 --mode count
python cim_tsp.py --model llama3_70b --mode timing
python scripts/verify_issue4.py
```

### 在报告中核对本次配置

同一次运行的计算报告和 `*.communication.json` 都包含相同的顶层 `configuration`。默认配置和通过 `--hardware`、`--config-dir`、`--routing` 指定的配置均按实际加载的值记录。

通过 Python 整模入口传入已调整的 TSP 规格时，`usable_mem_bytes` 记录容量预检可用的整片 MEM 字节数，`clock_ghz` 记录整模用来把周期换算为秒的时钟。CIM-TSP 从 `spec.native_reference_spec` 取共享系统规格，这两项写入 `configuration.hardware.shared_system`。

| 字段 | 可核对的内容 |
| --- | --- |
| `configuration.hardware` | 当前架构的容量、时钟、带宽和计算单元参数。CIM-TSP 分为 `topology`、`macro` 和 `shared_system`，例如 `shared_system.mem_read_bpc` 表示每个原生 MEM slice 的读带宽，单位为 byte/cycle。 |
| `configuration.execution.gemm` | 原生 GEMM 的调度、默认 `default_tile_mkn`、缓冲及启动代价。启用 `--auto-tile` 后，各局部算子的候选和选中分块见计算报告的 `tile_search`。 |
| `configuration.execution.vector` | 当前架构的 Vector 策略和复合算子参数。`policy.transfer_startup_cycles` 以周期计；CIM-TSP 使用共享的 TSP Vector 策略。 |
| `configuration.execution.blocks.parameters.to_fp32_cost` | 存储边界上每个元素转换至 FP32 的等价操作数。同组还列出转 INT8 和 FP32 倒数的代价。 |
| `configuration.routing` | LLaMA 为 `null`。DeepSeek-R1 为内置场景名 `spread`（默认）或 `concentrated`，或自定义 JSON 对象。自定义对象可直接另存为 `--routing` 输入，`assignments` 给出基础分配，可选 `overrides` 指定步号和层号的分配。实际命中见计算报告顶层的 `routing["step.1/layer.3"]` 等条目。 |

### 整模软件分块搜索

四个架构入口的 `--config-dir` 同时指定硬件与执行配置目录。整模计数、计时和候选分块共用该目录中的 `execution/vector.json` 与 `execution/blocks.json`。

四个架构的模型 timing 命令默认启用自动分块。可用 `--no-auto-tile` 单独运行固定配置，核对 `tile_search.baseline`。count 模式直接统计配置给定的分块。

```powershell
python tpu.py --model llama3_70b
python tsp.py --model deepseek_r1 --routing concentrated
```

一次运行固定请求、各片持有的权重、KV 和专家命中。向量算子尝试默认元素数的一半和两倍，跳过被局部宽度裁成相同大小的请求。GEMM 保留默认块及单轴减半、加倍的候选，遵守后端的对齐和上界。CIM-TSP 只允许改变 M，batch=1 的单行投影沿用原生块。各候选使用同一后端计时公式，按完整节点的并行波次与重复次数计时。容量检查覆盖活跃张量、常驻分片、临时区及后端私有存储。

TPU GEMM 额外组合默认 K 的 1、2、4、8、16 倍和默认 N 的 1、2 倍。对每种内层分块，比较 HBM 直达 VMEM（`bypass`）与经 CMEM 装入（`tiled`）。CMEM 面板沿 M 使用配置值，沿 N 尝试配置值及 1、2、4 个输出块。先评配置中的默认组合。同一节点所有参与核的有效内层块、实际路径、外层面板和槽数都相同的候选只评一次。各节点独立按时延选优，使用胜出路径的搬运量和缓冲占用。

对每个局部算子选出周期最少的合法候选，再把这组选择放回同一张 Decode 依赖图。回放时，同一物理片的计算按既定顺序串行，独立芯片可并行。PP 按发送和接收片传递就绪时间，TP 归约及专家合并等待所需输入。跨片事件和外部选词的耗时取零，原生存储服务已包含在算子周期中。整条路径同速时保留默认方案。若默认块超容量而候选可执行，报告给出默认块的容量诊断。

默认文件名为 `results/issue4/<架构>_<模型>_timing_auto_tile.json`。其中 `profiles`、`chips` 反映实际选中方案，`tile_search` 提供以下对照。

| 字段 | 读法 |
| --- | --- |
| `baseline`、`per_node_candidate`、`selected` | 分别为默认方案、逐节点选块组合与最终整模选择。各自报告计算关键路径周期、秒数、整片驻留峰值及工作区。 |
| `peak_chip_workspace_bytes`、`peak_private_bytes_per_unit` | 前者统计同一节点在整片上的临时区与显式选择工作区，后者分别统计各私有存储层级在单元上的峰值。原生 TSP 的 `weight_buffer` 取单次待装载权重的最大字节数。各层峰值可出现在不同节点。 |
| `selected_policy`、`saved_cycles`、`latency_reduction_fraction` | 选中策略、节省周期、相对默认时延的下降比例。默认方案不可执行时后两项为空。 |
| `profile_trials[profile][节点]` | 记录默认及选中的请求值，以及各候选的节点总周期或超容量原因。TPU GEMM 的每个可行候选还在 `per_tensorcore_shape` 中按不同的核内 GEMM 形状给出有效分块 `effective_mkn`、输入缓冲槽数 `input_buffer_slots`、总波次数 `matrix_waves`、免收填排的 K 边界数 `waived_k_boundaries`、对应的服务周期 `fill_drain_service_cycles_saved` 和该形状单次执行的 `cycles`。 |
| TPU GEMM 的 `default_cmem`、`selected_cmem` | 默认和选中的 CMEM 路径及请求分组。与 `selected_requested` 一起标识选中的组合。每个候选的 `per_tensorcore_shape[].cmem` 给出容量检查后的实际路径、面板、槽数和分配字节数。 |

运行 `python scripts/verify_issue4.py` 可复现四架构、两模型的对照和容量检查。汇总在 `results/issue4/acceptance/acceptance.json` 的各个 `cases.*.tile_search` 中。

### 默认放置

**Issue #4 整模默认分片。** 下表适用于四个架构的 `--model` 入口。PP 按连续层分段，注意力 TP 和 EP 可以共用芯片，表中按各段实际用片的并集求和。此处 DeepSeek-R1 的专家内部 TP 均为 1。执行采用 INT8 GEMM、INT32 累加和 INT8 压缩缓存，归一化、路由权重、专家返回和带权合并使用 FP32。`run_models.py --system` 使用 [Issue #6 紧凑整模放置](../../ARCHITECTURE.md#full-resident-minimum)。

| 架构 | LLaMA3-70B（初始 KV 4,096） | DeepSeek-R1（初始 KV 131,072） |
| --- | --- | --- |
| Ascend | PP3、TP1，共 3 片 | PP31、TP1、EP1，共 31 片 |
| TPU | PP3、TP1，共 3 片 | PP31、TP1、EP1，共 31 片 |
| TSP | PP78，首尾 TP16，中间 76 段 TP4，共 336 片 | PP61，第 0 层 TP16，第 1–2 层 TP8，第 3–59 层 TP32，第 60 层 TP128，MoE 层 EP52，共 4,942 片 |
| CIM-TSP | PP78，首尾 TP16，中间 76 段 TP4，共 336 片 | PP61，第 0 层 TP16，第 1–2 层 TP8，第 3–59 层 TP32，第 60 层 TP128，MoE 层 EP52，共 4,942 片 |

Ascend 和 TPU 使用相同的 DeepSeek-R1 层边界。前 30 段各负责连续两层，尾段独占第 60 层和词表投影。两种 TSP 均按一层一段放置 DeepSeek-R1，第 0 层含 Embedding。四种 TP 宽度将 128 个注意力头均分为每片 8、16、4、1 个头。每个 MoE 段的注意力首片同时负责路由、结果合并、共享专家和路由专家 0，另有 51 片专用于其余专家。中间 MoE 段各用 83 片，尾段用 179 片，全模型共 16 + 2 × 8 + 57 × 83 + 179 = 4,942 片。

默认请求的容量峰值来自上述 Issue #4 整模放置的两步 Decode 逐片报告，按整片 HBM 或单个半片 MEM 统计。LLaMA 列按源码指纹 `b6a091fb742b` 复核。Issue #6 紧凑整模放置的单序列含通信时延见[单请求性能表](../../README.md#llama-single-request)。

| 架构与存储 | 可用容量（B） | LLaMA3-70B 峰值（B） | DeepSeek-R1 峰值（B） |
| --- | ---: | ---: | ---: |
| Ascend 整片 HBM | 32,000,000,000 | 24,402,945,024 | 31,919,136,496 |
| TPU 整片 HBM | 34,359,738,368 | 24,385,476,608 | 23,400,833,856 |
| TSP 半片 MEM | 115,343,360 | 109,360,284 | 115,153,104 |
| CIM-TSP 半片 MEM | 115,343,360 | 109,362,308 | 115,162,696 |

省略所有放置参数时使用表中策略。`--plan` 可指定各段独立的物理芯片组。显式指定任一并行度参数会使用均匀分片生成器，复现自定义实验时可写全 `--pp`、`--tp`，以及 R1 的 `--ep`、`--etp`。例如 `python ascend.py --model deepseek_r1 --sequence-length 127 --pp 4 --tp 4 --ep 8 --etp 1` 可复现早期短上下文放置。修改长度或放置后会重新预检容量。

**MLA 与 Dense。** 61 层都执行吸收式 MLA。每个注意力 rank 保留完整的 Q 下投影、latent/位置下投影、压缩归一化权重和两份压缩缓存。Q 上投影、吸收矩阵、值上投影按头切，输出投影按输入通道切并做 INT32 all-reduce。为分别分配内容和 RoPE 通道，模型将 Q 上投影和 KV 下投影分别执行为两个本地 GEMM。投影按片内输出列分工，原生后端计入补齐和输入读取。Ascend、TPU 的 MLA 延续既有的片内分工。TSP、CIM-TSP 的整模 MLA 按下述 token 归属执行。RoPE 表预先生成；打分比例使用固定配置的 YaRN 系数平方除以 `sqrt(128+64)`。前 3 层执行 Dense SwiGLU，后 58 层进入 MoE。[固定模型配置](../../configs/models/deepseek_r1.json) · [上游注意力实现](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/modeling_deepseek.py)

每层、每 token 逻辑追加 512 B latent 和 64 B 位置分量。默认请求全模型每步逻辑追加 35,136 B，物理追加量再计各层 TP 副本。计算报告中可通过 `chips[].steps[].runs` 找到具体层对应的 `profiles`，查看 `kv.append` 的位置、缓冲区、动作与时间。

**TSP 与 CIM-TSP 的半片 KV 归属。** 每个注意力 TP 片的偶数位置归半片 0，奇数位置归半片 1。本地槽位为全局位置整除 2。每个槽位包含 512 个 latent 和 64 个位置通道，两个分量分别存储。RoPE 使用全局位置。默认请求开始时每侧已有 65,536 个 token，位置 131,072、131,073 依次写入半片 0、1 的本地槽位 65,536。两个分量只在当步所属半片追加。报告在 `kv.append` 中给出 `owner_unit`、`local_slot`、`valid_tokens_per_unit` 和 `appended_bytes_per_unit`。

每侧的 KV 按终态本地槽数分配。缓存张量的 `first_token_per_unit`、`token_stride` 和 `token_capacity_per_unit` 定义全局位置映射，`padded_slot_channel_shapes` 给出该序列在每侧的物理槽数与通道数，`bytes_per_unit` 计入原生对齐及 MEM 条带。QK、PV 在同一侧访问同一组 token。当前原生后端按补齐载荷建模，允许按两种方向读取同一片本地矩形，转置为符号视图，额外打包缓冲和转置周期取零。权重装载、私有缓冲和常规 MEM 读写仍按原生 GEMM 计量。

两个半片各自计算本地 token 的内容分数和位置分数。Softmax 按头合并全行 MAX 和 SUM，概率保留在原 token 所在侧。`pv.partial` 在每个非空半片沿本地 token 求和，生成该头的完整 INT32 latent 向量。`pv` 使用原生向量加法在首半片归约，再由 `weighted` 转为 INT8。两个半片均参与时，为接收的对侧向量按每头复用一份临时空间，单侧有数据时直接使用其 GEMM 结果。片内交接耗时取零，计算报告仍计入加法周期、MEM 服务及活跃缓冲。

**专家放置与路由。** Ascend 和 TPU 的每个 MoE 层将 256 个路由专家及 1 个共享专家全部放在该段的同一片上。TSP 和 CIM-TSP 将共享专家和路由专家 0 放在注意力首片，其余 255 个路由专家按编号连续分到另外 51 组，每片 5 个。共享专家每 token 执行一次，分派和返回均在路由器本片完成。自定义 `--plan` 使用完整的 PP stage 数组，每段含 `layers`、`chips`，可指定有序的 `attention_chips` 和 `expert_groups`（芯片 ID 的数组，每组首片负责返回）。可选 `expert_owners` 是长度 256 的组号数组，`shared_group` 是共享专家组号。分配给一片的专家权重跨步常驻，未命中的专家仍占容量。开启专家 TP 后，gate/up 沿中间列分片，down 的部分和归约完毕再由组首片输出 FP32。

每层由注意力组首片计算门控投影、sigmoid、带偏置的分组选取、top-8 和归一化权重的算子成本。命中 ID 来自固定路由场景，可选 `spread`、`concentrated` 或 JSON 文件。基础 `assignments` 只有一行，对应该序列，需含 8 个不同 ID，最多涉及 4 个路由组。下面的文件适用于 B=1，覆盖项的 `step`、`layer` 从 0 起算。固定场景用于形状与负载核算，模型不计算数值 logits 或预测命中 ID。

```json
{
  "assignments": [[0, 1, 2, 3, 4, 5, 6, 7]],
  "overrides": [
    {"step": 1, "layer": 3, "assignments": [[0, 16, 64, 80, 128, 144, 192, 208]]}
  ]
}
```

发送方按专家聚合被选中的 token 行，向该专家组各片发送 INT8 激活。组首片按原选择槽位返回 FP32 结果。共享专家单列，注意力组首片执行带权 combine、共享输出相加、存储转换和残差，然后将结果广播到同段注意力片。相同专家组依次收取和返回各专家的批次。路由索引和槽位顺序由场景提供，Issue #4 通信清单按张量有效载荷计字节。预检为首片保留独立的跨算子交换区（skip、归一化输入、索引、权重、全部路由返回和共享返回），可在 `resident_bytes_per_unit.moe_exchange_buffers` 对账。逐片时长累计本地计算与存储服务。Issue #6 在系统回放中调度上述传输。

**独立验收。** `scripts/verify_issue4.py` 从四个架构入口读取默认请求和放置，逐项核对两步 KV、层边界、每片头区间、专家归属、count/timing 动作、容量、MAC、通信依赖和超容量拒绝。它还逐段对比 Ascend 与 TPU、TSP 与 CIM-TSP 的放置。汇总保存在 `results/issue4/acceptance/acceptance.json`，其中 `placement_alignment` 记录架构间的对齐结果，`cases` 记录各架构独立的容量峰值。R1 的首个 MoE 层在 Ascend 和 TPU 上的 8 次分派全部落在本片。在两种 TSP 上，内置集中和分散场景都命中专家 0 一次，其余 7 次为远端分派。单层单步的远端路由激活和返回合计 7 × 7,168 × (1 + 4) = 250,880 B，最忙专家组的路由命中数分别为 5 和 1。这些字节数属于 Issue #4 默认分片的一次逻辑交换。物理逐跳流量和耗时见 [Issue #6 系统报告](../../ARCHITECTURE.md#system-interconnect)。

## 里程碑三 · LLaMA3-70B 全模型 Decode

独立脚本与四个架构入口使用同一套 LLaMA 默认值，初始 KV 为 4,096。Ascend 和 TPU 的三段分别负责 27、27、26 层。TSP 和 CIM-TSP 将第 0–1 层交给首段，第 2–77 层每层一段，第 78–79 层交给尾段。首段执行 Embedding，尾段执行最终 RMSNorm 和词表投影，共用 16 + 76 × 4 + 16 = 336 片。局部执行沿用各架构的单元数、带宽份额及原生算子计数。显式布局转换计入本地服务，片内额外路由耗时取零。

两种 TSP 的首尾 TP16 各片分到 4 个 Q 头和 1 个 KV 头，每个逻辑 KV 头在两片上各有一份。中间 TP4 各片持有 16 个 Q 头和 2 个独占的 KV 头。默认请求全模型每步逻辑追加 163,840 B，加上首尾四层的副本后，物理追加量为 172,032 B。

```powershell
foreach ($arch in 'ascend', 'tpu', 'tsp', 'cim_tsp') {
    foreach ($mode in 'count', 'timing') {
        .\.venv\Scripts\python.exe scripts/run_llama_model.py --architecture $arch --mode $mode
        if ($LASTEXITCODE -ne 0) { throw "Model failed for $arch ($mode)" }
    }
}
.\.venv\Scripts\python.exe -m unittest tests.models.test_llama_model -v
```

均匀分段时可直接指定 `--pp` 和 `--tp`。用 `python scripts/run_llama_model.py --architecture tsp --pp 20 --tp 16 --sequence-length 127` 可复现下文的短上下文容量失败。通过 `--plan plan.json` 可指定连续、左闭右开的层区间和有序 TP 芯片组。例如下面的放置将前 40 层交给芯片 10 和 12，将后 40 层交给芯片 20 和 22。各段允许有不同的 TP 片数。

```json
[
  {"layers": [0, 40], "chips": [10, 12]},
  {"layers": [40, 80], "chips": [20, 22]}
]
```

**逐片计算与驻留。** 默认计算文件是 `results/issue4/<架构>_llama_model_<模式>.json`。在 `chips` 中按芯片查看层区间、Q/KV 头、FFN 列和端点权重分片。Embedding 表按隐藏列切分，每个 rank 用同一 token ID 只读取所选行的本地列，再 all-gather 完整隐藏向量。尾段在各 rank 计算最终 RMSNorm，按词表列投影，在 rank 0 收齐 FP32 logits。Embedding 和输出权重分别驻留。每层独立持有权重和最终长度的 KV，片内各层共享同一对预计算 RoPE 表。首段、中间段、尾段的常驻字节分类列在 `resident_bytes_per_unit`。

先对所有放置检查常驻分配与活跃张量，再用原生 count 模式检查各算子的工作区和私有存储，全部通过后才开始 timing。容量失败时标准错误中的 JSON 给出芯片、半片或 HBM、stage、层或端点、节点以及所需与可用字节。上述 TSP 短上下文示例使用 PP20、TP16，首段芯片 0 的半片 0 在 lookup 时需要 142,128,448 B，可用 115,343,360 B。

**层级对账。** `schedule` 用 `step.0/layer.17/ffn.up` 这样的 ID 标出每次执行。按 stage 找到对应芯片，使用 `chips[].steps[步号].block` 查 `profiles` 的本地节点，即可取得这一层自己的权重分片和动作次数。具有相同局部形状、KV 有效长度和剩余容量的层可引用同一剖面。累加全模型动作时，每个芯片、每步、每层都计一次，首尾端点各按实际执行次数计入。每片每步的计算时间已按该片层数展开。`step_totals` 给出有效 MAC 和 KV 追加字节的逻辑量及含副本的执行量。

**跨片依赖。** 同目录的 `*.communication.json` 记录事件 ID、生产者、消费者、参与组、形状、dtype 和有效载荷。每层两次 TP all-reduce 使用 INT32 部分和。每次 PP 交接将完整 INT8 激活送达下一段的每个 rank，清单列出每份副本的发送片和接收片。载荷按逻辑张量计，物理链路流量和通信时间由 Issue #6 的拓扑模型确定。第一步收齐 logits 后，在尾段首片保留外部选词依赖，再把 INT32 token ID 送回首段；第二步的每层 KV append 同时依赖该层上一步的更新。选词和跨片事件均保留待计时字段，逐片计算秒数仅覆盖本地算子与原生存储服务。

## 里程碑二 · LLaMA3-70B Decoder Block

以下命令运行一个真实层，分别输出四个 TP rank 的放置、逐算子动作和单片计算时间。

```powershell
foreach ($arch in 'ascend', 'tpu', 'tsp', 'cim_tsp') {
    foreach ($mode in 'count', 'timing') {
        .\.venv\Scripts\python.exe scripts/run_llama_block.py --architecture $arch --mode $mode --layer 0 --tp 4 --batch 1 --sequence-length 127 --decode-steps 2
        if ($LASTEXITCODE -ne 0) { throw "Block failed for $arch ($mode)" }
    }
}
.\.venv\Scripts\python.exe -m unittest tests.models.test_llama_block -v
```

报告位于 `results/issue4/<架构>_llama_block_<模式>.json`。`chips` 给出全局 Q 头、KV 头和 FFN 中间列的左闭右开区间，`query_to_kv` 逐头记录绑定。复用执行记录要求 rank 的形状和各本地 GQA 组的 query 头数按序匹配。启动时预留终态 KV，每步按有效长度执行冷启动局部算子。

- **Ascend 与 TPU 的 GQA。** 每个 rank 为单序列的每个本地 KV 头保留一份 K 和 V。映射到该 KV 头的 `g` 个 query head 组成 QK `(g,D,L)` 或 PV `(g,L,D)`。按本地 KV 头派发独立任务。同一波有空闲核时，QK 继续切输出 token，PV 切输出通道，选项用尽后再切 query 行，直到占满该片计算单元或用尽独立原生输出块。Ascend 按 16 列边界切 N，TPU 沿用原生 GEMM 的逻辑列边界。每个输出元素在一核完成完整 K 归约。按 N 切分时计入各核重复读取的左操作数，按 query 行切分时计入重复的 KV 读取。
- **缓存与 softmax。** K 按通道、token 存储，V 按 token、通道存储。两者按最终长度预留，Ascend 另计 Cube 补齐。每步只追加新 token，每个 K/V 通道写一次。Softmax 优先在各核执行各个 query 头对应的行，尾波有空闲核时按 token 分行段，只在同一行内合并 MAX 和 SUM，每行求一次倒数。进入 QK、进出 softmax、恢复 context 头序的四次布局转换分别计 HBM 读写、UB 或 VMEM 暂存和源目标同时存活的容量。片内采用共享 HBM 地址视图，地址重排的指令开销、非连续访问的事务放大和 bank 冲突尚未标定。
- **TSP 与 CIM-TSP 的 GQA。** 两个半片按 rank 内实际 KV 头配对，每侧的 MEM 持有一组完整 K/V。该组的 query 头作为 GEMM 的 M 维，在同一半片计算 QK 和 PV。若剩一个 KV 头，K 按 token 奇偶分布，V 按输出通道均分。每侧只读本地有效 KV，追加的新 K 写入对应 token 的半片，V 各通道只写一次。片内 GEMM 每波取较慢一侧的周期。
- **半片交接与容量。** 完整 softmax 行优先放在对应 KV 半片，两个半片均分行数，奇数尾行再切 token。进入 QK、进出 softmax、恢复 context 的布局转换物化源和目标。各半片按实际读写量、原生补齐和 stream 宽度计入 MEM 与 stream 服务；`routed_bytes[src][dst]` 和 `peer_payload_bytes` 单列交接的有效字节。额外跨半片路由时延沿用片内交接假设取零，当前相邻块的端点服务按字节聚合。常驻 KV 按每个本地矩阵补齐并条带化，工作区与通信暂存另外逐半片核对。[双半片调度](../../src/models/resident_attention.py)

以上述初始 KV 为 127 的请求对账，`TP=4` 每片持有 16 个 Q 头和 2 个 KV 头，每片每步追加 512 B。两步的全组有效 MAC 分别为 857,735,168 和 857,751,552。将 `--tp` 改为 16 可检查 KV 复制：8 个逻辑 KV 头占用 16 个物理头副本，全组每步追加量从 2,048 B 增至 4,096 B。仅校验一个 Decoder Block 的驻留与计算。

## 里程碑一 · Dense FFN 上投影

在工程根目录运行以下命令，可以从四个已有架构后端获取真实投影的逐片结果。

```powershell
foreach ($arch in 'ascend', 'tpu', 'tsp', 'cim_tsp') {
    foreach ($mode in 'count', 'timing') {
        .\.venv\Scripts\python.exe scripts/run_projection.py --architecture $arch --mode $mode --model llama3_70b --layer 0 --tp 4 --batch 1 --sequence-length 127 --decode-steps 2
        if ($LASTEXITCODE -ne 0) { throw "Projection failed for $arch ($mode)" }
    }
}
.\.venv\Scripts\python.exe -m unittest tests.models.test_projection -v
```

报告默认写入 `results/issue4/`。用 `--output` 可指定其他输出文件。全仓测试发现和 `scripts/run_all.py --scope all` 均覆盖本里程碑的测试。

### 配置与范围

两个模型保留上游的完整 `config.json`，加载时校验固定版本的 Git blob。LLaMA3-70B 使用公开镜像获取文件，Meta 同版本对应的配置与镜像文件的 blob ID 均为 `2f26ee5614fe1336b244da1655ba55436f3f1499`。[官方文件目录](https://huggingface.co/api/models/meta-llama/Meta-Llama-3-70B/tree/c82494877ce7f6d7d317c56ec081328e382c72fe) · [镜像配置](https://huggingface.co/NousResearch/Meta-Llama-3-70B/raw/fdbf133d993d2b8157e518bfc8bc4570b2d31c45/config.json) · [DeepSeek-R1 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/config.json)

计算范围是指定层的一次 Dense FFN up GEMM，输入和权重采用项目的 INT8 假设，输出为 INT32。LLaMA 可选第 0 至 79 层，DeepSeek-R1 的 Dense 层为第 0 至 2 层。`sequence_length` 表示首步前已有的 KV 长度，`effective_lengths` 记录各步追加一个 token 后的有效长度。上投影形状只依赖 batch 和模型维度，各步复用同一份冷启动估算。报告的 MAC、动作量和耗时均为每步值。

### 逐片对账

1. 在 `chips` 中按芯片编号读取全局输出列区间，所有区间均为左闭右开。每片拥有对应的权重列和输出列，输入激活完整复制到每片、每个执行单元。单元的输入、权重、输出按各自原生分配计入驻留。HBM 架构还对该投影的所有单元分配求和并检查芯片上限。
2. 按 `chip_profile` 查找片内划分。`unit_slices` 的列区间相对于本片起始列，`local_run` 指向一个真实的单核、TensorCore 或单半片结果。形状相同且硬件配置一致的单元复用这一结果。余列按编号分给前面的执行单元，最多相差一列；每个单元至少分得一列。
3. 在 `resources` 中核对单元数和原生带宽份额。单片耗时取参与单元完成时间的最大值。片内交接取零，局部 GEMM 内的存储服务、补齐和流水仍按原生模型计时。
4. 在 `chip_profiles` 中按动作 ID 检查汇总，保留原生动作的单位、计数依据和角色。CIM 的 reference 和 summary 各自单列。为核对有效计算量，按芯片实际引用次数累加 `useful_macs`。LLaMA 示例每片 7168 列、58,720,256 MAC，四片合计 234,881,024 MAC。

本阶段报告只计一次投影的单片计算。Decoder 层与整模报告另外核算 KV 驻留和 PP/EP 放置，跨片传输由 Issue #6 计时。
