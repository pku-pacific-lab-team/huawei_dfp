# 配置、运行范围与指标

## 修改架构参数

运行入口每次启动均读取工程下的配置。以 TPU 的时钟为例，在 configs/hardware/tpu_v4_reference.json 的 parameters.clock_hz.value 中填写以 Hz 为单位的正数，重新运行相同负载，比较摘要中的 cycles 与 latency_us。以每周期定义的计算服务和以每秒字节数定义的存储服务会分别换算。报告工况为 1 GHz，修改时钟后，应同时检查 configs/energy 中的能耗系数适用点。各参数的单位、共享范围、取值依据见[参数来源](parameter-sources.md)。

| 配置 | 修改内容与约束 |
| --- | --- |
| hardware | 每项数值与 unit、scope 一起校验。容量和单元数按整数处理。可用容量受物理容量限制。CIM-TSP 通过 native_reference 与 macro_reference 引用共享 TSP 资源和阵列几何 |
| execution | 显式选择向量、块级或注意力调度策略。每项代价采用文件声明的作用域和单位 |
| models | Decode 读取的层数、隐藏维、头数、投影宽度、专家结构、上下文上限。上游版本见[模型来源](model-sources.md) |
| system | 物理布线、每方向带宽、包长、启动与传播时间、共享端口与缓冲。使用 --network-dir 指向含相应网络 JSON 的目录可单独对照互联参数 |
| energy | action_mapping 选择计费动作及单位换算。架构 profile 将动作映射为 pJ/MAC、pJ/op 或存储和链路的单位能量。缺少系数的非零动作会将小计标为 partial |
| workload | tiny_gemm.json 以及 operators 中的向量、归一化、FFN、注意力和 MoE 示例。可将任一示例复制到自选路径，用 --workload 指向它 |

## 模型范围

模型入口的 --scope full 运行模型实现支持的完整 Decode 图。报告复现用 --scope backbone。LLaMA 取 80 个解码层，省略词表输入输出开销。DeepSeek 取连续四层，按路由显式放置注意力和专家。--length 是第一个解码步骤之前的 KV 长度，--steps 控制连续步数，--batch 控制每步同时处理的请求数。报告的 DeepSeek 扫描包含成对路由样本，通用系统入口给出一次确定性路由回放。

## 时间与能量

模型摘要的 compute_cycles 是零网络计算图的关键路径。系统摘要的 system_us 覆盖全部解码步，system_us_per_step 是每步平均值。系统回放按依赖安排 TP、PP、专家分发与归约，按链路、共享端口和终端服务的资源竞争推进完成时间。关键路径分项可用于解释通信增加的可见等待。

单算子 dynamic_energy_pj 按实际动作计算。模型级 chip_dynamic_j 汇总各片执行的动态能量，系统级 dynamic_j 进一步加上已计费链路、端点存储和归约能量，effective_tops_per_w 使用有效运算数除以同一次运行的焦耳数再除以 10¹²。能耗范围不含静态功耗。表中的 Macro 面效是报告按文献的位宽与频率折算，片内和系统仿真均不估计物理面积。

路由扫描的候选池与样本选择分别使用 routing.json 中的两个种子前缀。发布参考值保留原实验使用的字符串，因而同样的层、步数和种子可复现相同专家序列。更改前缀会生成新的路由样本。
