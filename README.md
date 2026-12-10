# 存算架构系统级仿真器

本工程使用同一组算子契约评估 Ascend 910、TPU v4、TSP 和 CIM-TSP。可以单独运行一个算子、运行 LLaMA3-70B 或 DeepSeek-R1 的 Decode 计算图，也可以将片内计算和片间通信放到同一条时间轴上回放。第二阶段报告采用 12 nm、1 GHz、INT8 配置。正文中 Ascend 和 TPU 使用 64 片，附录中使用 8 片，两个版本共用 TSP、CIM-TSP 时延和单片 FFN 能耗。

## 快速开始

在工程根目录用 Python 3.12 运行以下命令。仿真与测试只用 Python 标准库。绘图依赖使用 `python -m pip install -r requirements.txt` 安装。

```powershell
python ascend.py --workload tiny_gemm.json
python tpu.py --workload operators/fp32_add.json
python tsp.py --workload operators/decode_attention.json
python cim_tsp.py --workload operators/swiglu_ffn.json --detail
python scripts/run_models.py llama3_70b tpu --level model --scope full --length 128
python scripts/run_models.py deepseek_r1 cim_tsp --level system --scope backbone --batch 1 --length 2048
```

单算子结果默认写入 `results/operators/<架构>/<负载>/`，模型与系统结果分别写入 `results/model/` 和 `results/system/` 下的对应架构、模型和范围目录。每次运行输出终端摘要、`summary.json` 与 `summary.csv`。用 `--output-dir` 为不同实验指定独立目录。添加 `--detail` 保存算子或模型账本，系统入口还可用 `--trace` 保存每个物理通信事件。仅需计数的单算子任务可用 `--mode count`。

## 工程导览

| 目录 | 用途 |
| --- | --- |
| `configs/` | 硬件库存与服务率、调度策略、模型维度、物理网络、动态能耗系数、示例负载 |
| `src/` | 架构后端、公共算子、计算图与系统回放 |
| `scripts/` | 模型与系统仿真、报告扫参、单片能耗及绘图 |
| `tools/energy/` | 离线系数换算、估算器工具链与冻结来源数据 |
| `tests/` | 算子、硬件、模型、网络与交付入口回归 |
| `deliverables/phase2/` | 成稿的六张图、两组扫描数据、表格数据与 Macro 面效文献参考 |

修改架构参数、理解输出单位和复核数值时，可查阅[配置与输出说明](docs/simulator.md)、[建模原理](docs/architecture.md)、[逐项参数依据](docs/parameter-sources.md)、[模型来源](docs/model-sources.md)、[能耗工具链](docs/energy-toolchain.md)和[重构数值对账](docs/regression.md)。

## 用交付数据重绘

在工程根目录安装依赖后，运行以下命令便可从随附的两份 JSON 重建六张图和六张表的数据。默认输出到 `deliverables/phase2/`。如需保留原件供比对，追加 `--output-dir results/phase2/redrawn`。交付原图使用 Microsoft YaHei 字体。

```powershell
python -m pip install -r requirements.txt
python scripts/plot_phase2.py --from-data
```

## 从头复现

以下命令使用 Python 3.12 和 PowerShell，依赖安装步骤同上。绘图支持 Microsoft YaHei、Noto Sans CJK SC 或 SimHei。

以下命令生成两个部署版本的时延扫描与关键路径分解。TSP 和 CIM-TSP 在两个版本中共用结果，只运行一次。

```powershell
foreach ($chips in 64, 8) {
    $architectures = if ($chips -eq 64) { 'ascend', 'tpu', 'tsp', 'cim_tsp' } else { 'ascend', 'tpu' }
    foreach ($arch in $architectures) {
        foreach ($model in 'llama3_70b', 'deepseek_r1') {
            $length = if ($model -eq 'llama3_70b') { 4096 } else { 131072 }
            python scripts/phase2_cases.py $arch $model --ascend-tpu-chips $chips
            if ($LASTEXITCODE -ne 0) { throw "时延扫描失败：$arch $model" }
            python scripts/phase2_cases.py $arch $model --batch 1 --length $length --breakdown --ascend-tpu-chips $chips
            if ($LASTEXITCODE -ne 0) { throw "时延分解失败：$arch $model" }
        }
    }
}
```

单片 FFN 能耗与部署片数无关。两个负载各运行一次，再生成正文、附录对应的数据与配图。

```powershell
foreach ($workload in 'llama3_8b_ffn', 'deepseek_r1_expert_ffn') {
    python scripts/run_single_chip_energy.py --workload $workload --batches 1 8 32 64
    if ($LASTEXITCODE -ne 0) { throw "单片能耗计算失败：$workload" }
}
python scripts/plot_phase2.py
```

## 输出位置

| 内容 | 位置 |
| --- | --- |
| 扫描点、容量状态和代表点分解 | `results/phase2/cases/`、`results/phase2/cases-8chip/` |
| 单片 FFN 逐点结果及 JSON、CSV 汇总 | `results/phase2/energy/<负载名>/` |
| 正文和附录的扫描、关键路径、能耗分项及指标依据 | [64 片逐点数据](deliverables/phase2/figure-data-64.json)、[8 片逐点数据](deliverables/phase2/figure-data-8.json) |
| 表2-1、2-2、2-3、5-1、6-1、A-1 | [表格数据](deliverables/phase2/table-data.json)，按表号索引，保留成稿中的单位和显示精度 |
| 图1-1、3-1、4-1、5-1、A-1、A-2 | [配图目录](deliverables/phase2/)中的六张 PNG，依次为架构图、64 片时延、64 片分解、单片 FFN 能耗、8 片时延和 8 片分解 |

回归测试命令为 `python -m unittest discover -s tests -t .`。
