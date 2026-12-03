# 验证记录与历史归档

Issue #2、#3、#4、#6 分别维护专项验收。全仓库单元测试使用 `python -m unittest discover -s tests -t . -v`。

| 范围 | 入口 | 结果及通过字段 |
| --- | --- | --- |
| Issue #2 原生模型 | `python scripts/verify_issue2.py` | [issue2/run/acceptance.json](issue2/run/acceptance.json)：`local_acceptance_passed` 与 A1—A5 |
| Issue #3 算子交付 | `python scripts/verify_issue3.py --require-complete` | 运行后查看 `issue3/run/acceptance.json`：`implemented_scope_passed` 表示登记范围通过；`full_issue_complete` 另核对原始验收映射、23 个模型块、内部待办及快照，仅表示本地粗粒度算子交付 |
| [Issue #4 整模 Decode](issue4/README.md) | `python scripts/verify_issue4.py` | `results/issue4/acceptance/acceptance.json` 核对模型单测、八组整模用例、四组放置对齐与源码快照，全部通过时 `status=passed` |
| [Issue #6 系统互联](../ARCHITECTURE.md#system-interconnect) | `python scripts/verify_issue6.py --scope backbone` 或 `python scripts/verify_issue6.py --scope full` | 每个范围独立生成并验收 8 案。查看 `results/issue6/<scope>/<run_id>/acceptance.json` 的 `passed`、`cases`、`unit_tests` 和 `native_single_chip_tests`。 |

Issue #6 验收按定向链路核对载荷、时序和资源互斥，按事件核对 INT32 加法和端点收发字节。两种 TSP 还逐案比较基线路由的拓扑、放置、逻辑事件、逐包路由和链路流量。DeepSeek 的四类合成情景各有四个种子。验收按种子重建专家选择，重新运行对应的片内计算、网络回放与容量检查，逐条比对专家轨迹、参考跨架字节、命中物理组数和每步时延，然后重算各情景统计。绘图时还逐种子核对所有架构使用相同轨迹，且 backbone 对应层与整模一致。

对于生成或导入的配对报告，系统入口用请求、分片和逐片算子记录重建通信事件，核对张量形状、数据类型、专家路由、源片与目标片。正式验收核对输入报告、网络配置、逻辑事件和逐跳账本的哈希，还从计算 DAG 重新执行基线路由，逐条比对动作账本，并核对每步完成时刻、整模时延及吞吐量。Ascend 和 TPU 按每片的发送、接收方向分别累加并发速率，核对配置上限。四种架构均按逻辑片号复算容量峰值，核对物理槽位、容量上限和汇总利用率。两种 TSP 还逐半片核对 SRAM 峰值，并按物理槽位核对端点缓冲窗口和中转暂存。缺少链路时序参数时，两种 TSP 的逐案结果标记为 `missing_parameters`，可行片数上界和已证明的最少片数均为空。

绘图按同一源码指纹配对两个范围。Issue #6 源码指纹将 Python 与 JSON 源文件的 CRLF 统一为 LF，并按相对路径排序。输入报告、逐跳账本和已验收的 `system.json` 按原始文件字节校验。目录中有验收报告时，绘图还会核对运行目录、范围和通过状态。直接运行 `--system` 生成的完整矩阵也可以绘图，正式验收状态以 `acceptance.json` 为准。

复核三张图时，从默认生成的 DeepSeek 案例的 `system.json` 读取 `route_scenarios`。回放柱高取 16 条合成轨迹每步系统时延的等权平均，线段两端取全部 16 条的最小值和最大值。DeepSeek 外推柱的均值和两端点均按 backbone 的对应值乘以 61/4。LLaMA 使用单次回放值，外推倍率为 80/80。逐情景、逐种子的配对结果见 `results/issue6/route_scenario_comparison.json`。

<a id="issue6-reference-results"></a>

**默认系统时延的可复算样例（毫秒/Decode 步）。** 本表对应模拟器指纹 `d7941816b5b7` 开头的两次运行，backbone 为 `20261202T200450Z-c9fcbe89`，整模为 `20261202T200451Z-ad0870be`。LLaMA 取基线路由，DeepSeek 取 16 条合成轨迹等权平均，口径与三张对照图相同。两个范围都用 batch 1 和两步 Decode，所有时延的状态均为 `assumed`。其他版本或请求请读取相应运行目录。

| 模型和范围 | Ascend 910 | TPU v4 | TSP | TSP-CIM |
| --- | ---: | ---: | ---: | ---: |
| LLaMA3-70B 整模 | 256.052 | 530.606 | 7.104 | 4.470 |
| LLaMA3-70B backbone | 254.376 | 524.201 | 7.109 | 4.447 |
| DeepSeek-R1 整模 | 2,677.569 | 7,870.120 | 87.838 | 47.027 |
| DeepSeek-R1 四层 backbone | 177.590 | 523.827 | 5.717 | 3.105 |

原生 TSP 的 LLaMA 整模用 330 片，backbone 用 320 片。首尾层改用 TP9 后，基线计算关键路径从 5,236.978 降至 5,195.467 µs/步，系统回放增加的时间从 1,871.545 升至 1,908.946 µs/步。两项相加，整模比 backbone 略低约 4.11 µs/步。两者的活跃片数和映射见各自的 `system.json`。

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
| `../results/issue4/acceptance/` | Issue #4 专项脚本生成的计算、通信和验收报告，可从对应工程版本重新生成 |
| `../results/issue6/<scope>/<run_id>/` | 每次系统回放使用独立目录保存输入、单案报告、逐跳账本和矩阵汇总。运行专项验收后，同目录增加验收结果与测试日志。 |
| [archive/2026-11-18-cleanup/](archive/2026-11-18-cleanup/README.md) | 本次清理前的验证材料、迁移基线、旧源码备份和一次性脚本；原路径保存在压缩包内 |
| `../results/` | 可再生输出。顶层仿真报告可用 `scripts/clear_results.ps1` 清理 |
| `../tmp/` | 临时工作目录；需要保留的基线必须随验证材料一起归档，不能只记录一个被 Git 忽略的路径 |

以后需要保留历史验收时，将原始输出及依赖的基线一并归档，记录原路径、文件哈希、对应版本和当时的验收状态，再更新对应 Issue 的输出。同一 Issue 避免并列维护多个声称代表当前状态的 `run/` 目录。临时实验可使用 `--output-dir results/<实验名>`。Issue #2 和 #3 的验收脚本各自保护对方的证据树，Issue #4 同时保护这两棵证据树。

硬件规格归档另见 [configs/archive/](../configs/archive/README.md)。原生参数来源使用[硬件台账](../calibration/parameter_source_audit.json)，Issue #3 新增执行策略使用[执行参数台账](../calibration/operator_execution_audit.json)；这些都不属于生成文件的清理范围。

Issue #3 普通回归不带 `--require-complete`；正式交付必须带该选项并满足 `full_issue_complete=true`，否则退出 1。批量入口使用 `--require-complete` / `-RequireComplete`，仅约束 Issue #3，汇总中记录验收模式。生成目录 `validation/issue3/run/` 保持 Git 忽略。
