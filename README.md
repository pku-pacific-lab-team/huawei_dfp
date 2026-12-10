# CIM-TSP 存算架构系统性评估

本工程复现第二阶段交付件三中的 LLaMA3-70B 和 DeepSeek-R1 评估。正文采用 Ascend、TPU 各 64 片，附录采用各 8 片。两种部署共用 TSP、CIM-TSP 的时延数据和单片 FFN 能耗。工程提供[六张报告原图与逐点数据](deliverables/phase2/)、[六张表的列名和逐格数据](deliverables/phase2/table-data.json)和[仿真架构说明](ARCHITECTURE.md)。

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
