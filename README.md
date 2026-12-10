# CIM-TSP 存算架构系统性评估

本工程复现第二阶段交付件三中的 LLaMA3-70B 和 DeepSeek-R1 评估。正式报告正文采用 Ascend、TPU 各 64 片，附录采用各 8 片。两种部署共用 TSP、CIM-TSP 的时延数据和单片 FFN 能耗。报告、逐点数据和运行参数见[中文成稿](deliverables/phase2/CIM-TSP存算架构系统性评估报告.md)、[64 片逐点数据](deliverables/phase2/figures/figure-data.json)、[8 片逐点数据](deliverables/phase2/figures-8chip/figure-data.json)和[仿真架构说明](ARCHITECTURE.md)。

## 从头复现

在工程根目录使用 Python 3.12 和 PowerShell。安装绘图依赖，系统字体使用 Microsoft YaHei、Noto Sans CJK SC 或 SimHei。

```powershell
python -m pip install -r requirements.txt
```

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
foreach ($chips in 64, 8) {
    python scripts/plot_phase2.py --ascend-tpu-chips $chips
    if ($LASTEXITCODE -ne 0) { throw "绘图失败：$chips" }
}
```

## 输出位置

| 内容 | 位置 |
| --- | --- |
| 扫描点、容量状态和代表点分解 | `results/phase2/cases/`、`results/phase2/cases-8chip/` |
| 单片 FFN 逐点结果及 JSON、CSV 汇总 | `results/phase2/energy/<负载名>/` |
| 两版逐点数据、配图和复现说明 | `deliverables/phase2/figures/`、`deliverables/phase2/figures-8chip/` |
| 64 片和 8 片自动生成的图表摘要 | `deliverables/phase2/dfp-system-evaluation.md`、`deliverables/phase2/dfp-system-evaluation-8chip.md`。重绘时覆盖这两份摘要。正式报告见页首的中文成稿。 |
| 中文成稿的架构图和五张结果图 | `deliverables/phase2/report-figures/`。64 片绘图命令同时生成图1-1，五张结果排版图随成稿提供。 |

仅更新表 6 的 Macro 面效时，运行 `python scripts/phase2_ae.py`。该命令复用已保存的逐点数据。回归测试命令为 `python -m unittest discover -s tests -t .`。
