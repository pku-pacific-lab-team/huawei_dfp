# 四种架构的单序列 Decode 带宽与算力对照

下面的全参数表归档于模拟器指纹 `4531dc767007`；该版本的原生 TSP 使用行窗口平均端口预约。当前提交使用逐传输区间预约，当前验收与参数复跑数据见[验证记录](../README.md)。

每次运行一条序列，模型开启 auto-tiling，连续 Decode 两步。每步生成一个 token。系统时延取这两步含片间通信的平均值。所有对照保留同一架构和模型范围的层分配、TP 宽度、物理放置、时钟和容量。只修改表中指定的资源参数，允许模拟器根据新参数重新选择 tile。

| 模型范围 | 初始 KV 长度 | 执行内容 | 活跃片数（Ascend / TPU / TSP / CIM-TSP） |
|---|---:|---|---|
| LLaMA3-70B 整模 | 4,096 | 从 embedding 到词表输出，80 个 decoder 层 | 3 / 3 / 330 / 330 |
| LLaMA3-70B backbone | 4,096 | 以隐藏状态为输入和输出，执行全部 80 层 | 3 / 3 / 320 / 320 |
| DeepSeek-R1 整模 | 131,072 | 从 embedding 到词表输出，61 个 decoder 层 | 22 / 20 / 3,173 / 3,173 |
| DeepSeek-R1 backbone | 131,072 | 以隐藏状态为输入和输出，执行第 30–33 层（从 0 计数） | 2 / 2 / 216 / 216 |

DeepSeek 使用 Issue #6 的四类合成专家路由，每类取种子 0–3。每次按同一轨迹比较基线与参数变动，核对每步每层的专家选择。四种架构共用相同轨迹。四层 backbone 的专家选择取自整模轨迹的对应层。汇总值为 16 条路线等权平均，时延降幅为 `100 × (1 − 对照均值 / 基线均值)`。极值与逐路线结果用于查看路由差异，这些合成轨迹的等权重不代表线上请求频率。

## 自动分块基线

系统时延单位为 ms/步。本表使用的仿真源码指纹为 `4531dc767007`。下列四个范围均执行了本范围的计算与网络回放。

| 模型范围 | Ascend 910 | TPU v4 | 原生 TSP | CIM-TSP |
|---|---:|---:|---:|---:|
| LLaMA3-70B 整模 | 117.824 | 106.679 | 4.304 | 3.993 |
| LLaMA3-70B backbone | 116.149 | 105.132 | 4.298 | 3.998 |
| DeepSeek-R1 整模 | 2,652.082 | 2,828.872 | 48.292 | 40.929 |
| DeepSeek-R1 四层 backbone | 175.911 | 186.592 | 3.148 | 2.702 |

配套图从同一份 `audit.json` 的 `baseline.mean_ms` 读取这 16 个值。整模和 backbone 图标注到小数点后三位，外推图用未舍入的 backbone 均值乘以相应层数比。三张图的 DeepSeek 回放柱均取 16 条专家路由的等权平均。[自动分块整模图](../../results/issue6/decode-coverage-4531dc767007/model_latency_full_auto_tile.svg) · [自动分块 backbone 图](../../results/issue6/decode-coverage-4531dc767007/model_latency_backbone_auto_tile.svg) · [自动分块外推与整模回放](../../results/issue6/decode-coverage-4531dc767007/model_latency_extrapolated_vs_full_auto_tile.svg)

DeepSeek 整模 16 条路线的最小至最大时延依次为 Ascend 的 2,651.700–2,652.477 ms、TPU 的 2,828.806–2,828.972 ms、原生 TSP 的 46.557–50.376 ms 和 CIM-TSP 的 39.218–42.974 ms。

## 资源参数变化对系统时延的影响

下表均为相对各自基线的时延降幅。正值为耗时缩短，负值为耗时增加。各项单独回放，联合调整的结果也独立回放。百分比描述含网时延对相应资源的敏感性。测算资源忙碌比例需要另行统计服务和重叠时间。

| 架构及调整项 | LLaMA 整模 | LLaMA backbone | DeepSeek 整模 | DeepSeek 四层 backbone |
|---|---:|---:|---:|---:|
| Ascend HBM 带宽 ×2 | 26.89% | 26.90% | 28.50% | 28.51% |
| Ascend L2 带宽 ×2 | 22.66% | 22.65% | 21.08% | 21.11% |
| Ascend HBM 与 L2 带宽均 ×2 | 49.57% | 49.56% | 49.88% | 49.92% |
| Ascend Cube 每拍 MAC 数 ×2 | 0.003% | 0.003% | 0.003% | 0.003% |
| TPU HBM 带宽 ×2 | 1.14% | 1.15% | 1.26% | 1.26% |
| TPU VMEM 带宽 ×2 | 16.24% | 16.24% | 10.26% | 10.39% |
| TPU MXU 每拍 MAC 数 ×2 | 26.67% | 26.60% | 27.32% | 27.17% |
| TPU MXU 与 VMEM 均 ×2 | 31.80% | 31.74% | 37.53% | 37.49% |
| 原生 TSP 每方向 stream 数 ×2 | 2.41% | 2.46% | 1.91% | 1.91% |
| 原生 TSP 链路与端点带宽均 ×2 | 20.62% | 20.89% | 2.40% | 3.11% |
| 原生 TSP MXM 首结果延迟 20 → 10 拍 | 6.87% | 6.83% | 13.65% | 9.96% |
| CIM-TSP 链路与端点带宽均 ×2 | 21.01% | 21.53% | 1.55% | 3.48% |
| CIM-TSP 每方向 stream 数 ×2 | 4.22% | 4.45% | 4.85% | 4.83% |
| CIM-TSP Macro 输入服务间隔 8 → 4 拍 | −0.77% | −0.43% | −2.04% | −0.67% |

两种 TSP 的结果随工作负载变化。原生 TSP 的 DeepSeek 整模对 MXM 首结果延迟比对片间带宽更敏感。CIM-TSP 的 DeepSeek 整模将每跳传播时间减半，系统时延下降 5.93%，高于链路和端点带宽同时翻倍的 1.55%。Macro 输入间隔减半时，系统时延从 40.929 增至 41.765 ms。即使把每拍访存预约固定在基线，零网络回放也从 33.099 缩短至 32.950 ms，而含网回放增至 41.326 ms。评估这一流水改动须保留计算与通信的执行时序。

## 验证记录

四种架构合计 108 个参数条件（含基线），依次为 26、23、29、30 个。LLaMA 的两个范围各有一组输入，DeepSeek 的两个范围各取 16 条路线，共核对 `108 × (1 + 1 + 16 + 16) = 3,672` 条记录。逐案比较活跃片数、物理映射、通信事件、流量及容量。LLaMA 整模重新生成的 80 项带宽和 32 项算力及流水对照与原账本逐项相同，两份账本共享四个基线。其余三个范围的 324 项独立复核与扫描账本的逐步时延、通信流量及容量峰值完全一致。[108 项参数对照表](../../results/issue6/decode-coverage-4531dc767007/comparison.md) · [逐路线数据与校验摘要](../../results/issue6/decode-coverage-4531dc767007/audit.json)

该指纹下的历史固定分块正式验收已通过，整模和 backbone 各 8/8。每次验收均包含 28 个系统测试和 221 个原生单片测试。分片、物理映射和 DeepSeek 专家轨迹均与本次自动分块的参考输入一致。[整模验收](../../results/issue6/full/20261206T160749Z-6d779ad7/acceptance.json) · [backbone 验收](../../results/issue6/backbone/20261206T160749Z-26250625/acceptance.json)

自动分块成为日常计时设置后，以源码指纹 `ff722a2096d7` 重新执行了两组正式验收，整模和 backbone 各通过 8/8。16 个基线时延、逐路线时延和活跃片数与本表的账本吻合。当时生成的三张图直接取自这两个运行。[自动分块整模验收](../../results/issue6/full/20261206T172935Z-bcd712ca/acceptance.json) · [自动分块 backbone 验收](../../results/issue6/backbone/20261206T172936Z-13ae0f92/acceptance.json)

## 复现

已有本表的验证账本和对应参考运行目录时，可直接重绘三张配套图并生成对照表。

```powershell
python validation/issue6/verify_decode_coverage.py --plot-audit results/issue6/decode-coverage-4531dc767007/audit.json
```

在仓库根目录运行以下命令。有相同源码指纹及生成脚本指纹的 LLaMA 整模带宽和算力账本时，可复用第 3、4 行的结果。每条扫描记录和独立探针绑定两类指纹、已验收的运行 ID 与案例文件哈希、范围、模型、架构、参数和路由。损坏或旧格式的记录将重算。

```powershell
python scripts/verify_issue6.py --scope backbone
python scripts/verify_issue6.py --scope full
python validation/issue6/verify_decode_bandwidth.py
python validation/issue6/verify_decode_compute.py
python validation/issue6/verify_decode_coverage.py --workers 6
python validation/issue6/verify_decode_coverage.py --direct-probes --workers 2
python validation/issue6/verify_decode_coverage.py --summarize
```

前两个命令执行当前 Issue #6 的自动分块正式验收。后五个命令生成自动分块的参数对照。驱动从已通过八案验收的报告中读取参考分片和路由。逐案用当前模拟器重建计算图、回放网络，再核对每步时延与容量峰值。为缩短路由扫描耗时，同一硬件配置可复用相同形状、常驻空间与搜索策略的片内算子记录。独立复核对 LLaMA backbone 及 DeepSeek 两个范围的每种参数对照都调用原模型入口，关闭这层缓存。DeepSeek 的独立复核使用 `dispersed_high` 情景的种子 3。

按架构选择参数对照。Ascend 区分 HBM、L2、片内传输路径、Cube 与向量单元。TPU 区分 HBM、VMEM、CMEM、MXU 与向量单元。两种 TSP 分别评估本地 MEM、stream、向量单元、片间链路、端点、端点归约和每跳传播。原生 TSP 单独调整 MXM 首结果延迟与行启动间隔，CIM-TSP 单独调整 INT32 写出和 Macro 输入服务。另有固定行流水每拍带宽预约的对照，可区分流水提速本身和访存争用变化。原生 TSP 和 CIM-TSP 的流水实验均为模型参数敏感性试验。

独立复核还保存代表层的算子明细。LLaMA 取第 40 层，每步选择 block 耗时最长的 TP rank。DeepSeek 取第 30 层，每步对 MLA block、router、每次专家调用及 combine 分别选择耗时最长的逻辑片，文件中的 `rank` 为该片的全局逻辑编号。并行专家的局部耗时分别呈现。以 DeepSeek 整模的这条路线为例，TPU 的 MXU 每拍 MAC 数翻倍时，MLA 的 `pv` 从 20.108 降至 12.118 ms，`content.score` 从 17.462 降至 13.468 ms，均取两个 Decode 步的算子耗时均值。
