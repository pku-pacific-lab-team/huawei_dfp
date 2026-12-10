"""Rebuild Phase 2 figures and table data from simulator outputs or saved plotting data."""
import argparse
from collections import Counter
import json
import math
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fonts
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.phase2_cases import BATCHES, DATA, KV_LENGTHS, case_directory
from scripts.run_single_chip_energy import _csv_row
from src.models.chip import load_hardware
from src.models.config import load_model
from src.models.deepseek_placement import recommended_stages
from src.system.placement import high_compute_stages
from src.system.topology import load_config

OUT = ROOT / "deliverables" / "phase2"
ARCH = ("ascend", "tpu", "tsp", "cim_tsp")
NAMES = ("Ascend 910", "TPU v4", "TSP", "CIM-TSP")
MODELS = ("llama3_70b", "deepseek_r1")
COLORS = ("#233E63", "#698ABB", "#B67940", "#398078")
INK = "#172d3a"
GRID = "#d9e1e4"
MACRO_CONFIG = "configs/hardware/cim_macro.json"


def setup(out=OUT):
    families = {f.name for f in fonts.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in families), None)
    if family is None:
        raise ValueError("Install a Simplified Chinese plotting font")
    plt.rcParams.update({"font.family": family, "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "axes.unicode_minus": False})
    out.mkdir(parents=True, exist_ok=True)

def simulator_architecture(out):
    """Draw the two report workloads and their shared chip execution backends."""
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.6, 5.55))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1000), ylim=(525, 0))
    ax.set_axis_off()
    navy, blue, teal = "#233853", "#365a82", "#428478"
    rule, body = "#bac7d1", "#384550"

    def label(x, y, text, *, size=11, color=body, bold=False, align="left"):
        ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def panel(x, y, width, height, fill="white"):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=fill,
                               edgecolor=rule, linewidth=.85))

    def connector(x, top, bottom, text):
        ax.annotate("", xy=(x, bottom), xytext=(x, top),
                    arrowprops=dict(arrowstyle="-|>", color=navy, lw=1.15,
                                    shrinkA=0, shrinkB=0, mutation_scale=10))
        label(x + 12, (top + bottom) / 2, text, size=10)

    for x, heading, accent, line1, line2 in (
        (18, "多片推理请求", blue, "LLaMA3-70B 的 80 层或 DeepSeek-R1 连续四层",
         "按批量、初始 KV 长度和并行部署展开模型"),
        (512, "单片 FFN 请求", teal, "LLaMA3-8B 单层 FFN 或 DeepSeek-R1 单个专家 FFN",
         "给定 token 数，展开 gate、up、激活和 down 算子"),
    ):
        panel(x, 12, 470, 104)
        ax.plot([x, x + 470], [12, 12], color=accent, lw=2)
        label(x + 16, 35, heading, size=14, color=navy, bold=True)
        label(x + 16, 69, line1)
        label(x + 16, 94, line2)
    connector(46, 117, 328, "片间\n通信\n事件")
    connector(230, 117, 154, "逐片算子与张量形状")
    connector(690, 117, 154, "单片算子与张量形状")

    panel(114, 156, 868, 121, "#f6f7f9")
    label(130, 180, "片内执行后端", size=14, color=navy, bold=True)
    label(966, 180, "按片上容量分块，按选定架构的流水和带宽约束调度",
          align="right")
    ax.plot([130, 966], [201, 201], color=rule, lw=.8)
    for i, (name, unit) in enumerate(zip(NAMES, (
        "AI Core · Cube / Vector", "TensorCore · MXU / Vector",
        "半片 · MXM / VXM", "半片 · CIM Cluster / VXM",
    ))):
        x = 114 + 217 * i
        if i:
            ax.plot([x, x], [213, 265], color=rule, lw=.8)
        label(x + 108.5, 225, name, size=12.5, color=navy, bold=True, align="center")
        label(x + 108.5, 252, unit, size=10.5, align="center")
    connector(230, 278, 328, "算子执行周期")
    connector(690, 278, 328, "动作计数、FFN 执行周期")

    for x, heading, line1, line2, line3, result, accent in (
        (18, "片间拓扑与事件回放", "按数据依赖安排计算、TP 归约、PP 传输与专家通信",
         "由链路带宽和共享端口占用确定传输完成时间",
         "沿关键路径统计各类算子耗时和未被隐藏的通信等待",
         "系统执行时延（ms）及关键路径分解", blue),
        (512, "单片动态能耗核算", "动态能量 = Σ（动作计数 × 对应单位能量）",
         "动态能效 = 有效运算数 ÷ 动态能量",
         "平均动态功耗 = 动态能量 ÷ 执行时间",
         "整批 FFN 动态能量（mJ）与动态能效（TOPS/W）", teal),
    ):
        panel(x, 330, 470, 177)
        label(x + 16, 354, heading, size=14, color=navy, bold=True)
        label(x + 16, 388, line1)
        label(x + 16, 414, line2)
        label(x + 16, 440, line3)
        ax.plot([x + 16, x + 454], [463, 463], color=rule, lw=.8)
        label(x + 16, 485, result, size=11, color=accent, bold=True)
    fig.savefig(out / "simulator-architecture.png", dpi=180)
    plt.close(fig)

def specs_and_deployment(hbm_chips=64):
    peaks, stores, bandwidth = [], [], []
    for arch in ARCH:
        hw = load_hardware(arch)
        op = json.loads((ROOT / "configs/energy/profiles" / f"{arch}.json").read_bytes())["operating_point"]
        assert op["process_nm"] == 12 and op["clock_hz"] == 10**9
        if arch in ("ascend", "tpu"):
            fields = hw.chip if arch == "ascend" else hw.values
            clock = hw.clock_ghz * 1e9 if arch == "ascend" else fields["clock_hz"]
            peaks.append(hw.derived()["chip_int8_peak_tops"])
            size, unit = (10**9, "GB") if arch == "ascend" else (2**30, "GiB")
            stores.append(f"{fields['hbm_physical_bytes']/size:g} {unit} HBM")
            bandwidth.append(f"HBM {fields['hbm_bandwidth_bytes_per_second']/1e12:g} TB/s")
        else:
            native = hw if arch == "tsp" else hw.native_reference_spec
            clock = native.clock_freq_ghz * 1e9
            peak = hw.peak_tops() if arch == "tsp" else hw.derived()["int8_tops_chip"]["value"]
            peaks.append(peak)
            memory = f"{native.mem_total_bytes/2**20:g} MiB MEM"
            if arch == "cim_tsp":
                memory += f" + {hw.inventory()['macro_weight_resident_bytes']/2**20:g} MiB 权重 SRAM"
            stores.append(memory)
            rates = [native.mem_n_slices * native.values[f"mem_{key}_bpc"] * clock / 1e12
                     for key in ("read", "write")]
            bandwidth.append(f"MEM {sum(rates):g} TB/s")
        assert clock == op["clock_hz"]
    fabric_labels = (("hccs","pcie","roce"), ("ici",), ("local","node","rack"), ("local","node","rack"))
    links = []
    for arch, names in zip(ARCH, fabric_labels):
        rates = load_config(arch)["bandwidth"]
        links.append(" · ".join(f"{name.upper()} {rates[name]['value']:g}" for name in names)
                     if arch in ("ascend","tpu") else f"Dragonfly 各类链路 {rates['rack']['value']:g}")
    specs = [[name, f"{peak:.0f}", store, bw, link]
             for name,peak,store,bw,link in zip(NAMES,peaks,stores,bandwidth,links)]
    dense = [f"{hbm_chips} 片 = PP1 × TP{hbm_chips}"]*2 + ["320 片 = PP80 × TP4"]*2
    moe = []
    for arch in ARCH:
        stages = high_compute_stages("deepseek_r1", arch, backbone=True, hbm_chips=hbm_chips)
        if stages is None:
            stages = recommended_stages(load_model("deepseek_r1"), arch, backbone=True)
        tp, = {len(s["attention_chips"]) for s in stages}
        ep, = {len(s["expert_groups"]) for s in stages}
        etp, = {len(group) for s in stages for group in s["expert_groups"]}
        chips = len({chip for s in stages for chip in s["chips"]})
        pp = len(stages)
        if arch in ("ascend", "tpu"):
            assert chips == pp * tp == pp * ep * etp
            layout = f"PP{pp} × TP{tp} = PP{pp} × EP{ep} × ETP{etp}"
        else:
            assert chips == pp * (tp + ep * etp)
            layout = f"PP{pp} ×（TP{tp} + EP{ep} × ETP{etp}）"
        moe.append(f"{chips} 片 = {layout}")
    racks = "LLaMA 5 架，DeepSeek 4 架"
    hbm_nets = (["1 台八片服务器（2 个四片 HCCS 组，组间经 PCIe）", "2 × 2 × 2 ICI 网格"]
                if hbm_chips == 8 else ["8 台八片服务器，1 个 RoCE 叶节点", "4 × 4 × 4 ICI 电气域"])
    nets = [*hbm_nets, racks, racks]
    deployments = list(map(list, zip(NAMES, dense, moe, nets)))
    return specs, deployments

def load_cases(hbm_chips=64):
    cases, reps = {}, {}
    for model in MODELS:
        for arch in ARCH:
            directory = case_directory(arch, hbm_chips)
            for b in BATCHES:
                for n in KV_LENGTHS[model]:
                    f = directory / f"{arch}_{model}_{b}_{n}.json"
                    r = json.loads(f.read_bytes())
                    assert (r["architecture"],r["model"],r["request"]["batch"],r["request"]["sequence_length"]) == (arch,model,b,n)
                    assert r["status"] in {"ok", "capacity_exceeded"} and r["request"]["decode_steps"] == 2
                    if r["status"] == "ok":
                        chips = hbm_chips if arch in ("ascend", "tpu") else (320 if model == MODELS[0] else 256)
                        assert r["active_chips"] == chips and r["ms_per_step"] > 0
                        assert len(r["samples"]) == (1 if model == MODELS[0] else 16)
                    cases[model,arch,b,n] = r
            n = 4096 if model == MODELS[0] else 131072
            reps[model,arch] = json.loads((directory/f"{arch}_{model}_1_{n}_breakdown.json").read_bytes())
    for (model, arch), rep in reps.items():
        assert rep["status"] == "ok" and len(rep["samples"]) == (1 if model == MODELS[0] else 16)
        for s in rep["samples"]:
            assert math.isclose(sum(s["breakdown_ms"].values()), s["ms_per_step"])
        n = rep["request"]["sequence_length"]
        scan = cases[model, arch, 1, n]
        assert rep["active_chips"] == scan["active_chips"] and rep["mapping_hash"] == scan["mapping_hash"]
        assert math.isclose(rep["ms_per_step"], scan["ms_per_step"])
        if model == "deepseek_r1":
            assert [s["trace_sha256"] for s in rep["samples"]] == [s["trace_sha256"] for s in scan["samples"]]
    for b in BATCHES:
        for n in KV_LENGTHS["deepseek_r1"]:
            paired = [[s["trace_sha256"] for s in r["samples"]] for a in ARCH
                      if (r := cases["deepseek_r1",a,b,n])["status"] == "ok"]
            assert len(paired) > 0 and all(len(p)==16 and p == paired[0] for p in paired)
    ref = [s["trace_sha256"] for s in reps["deepseek_r1","tsp"]["samples"]]
    assert all([s["trace_sha256"] for s in reps["deepseek_r1",a]["samples"]] == ref for a in ARCH)
    for r in (*cases.values(), *reps.values()):
        if (r["model"], r["architecture"], r["status"]) == ("llama3_70b", "cim_tsp", "ok"):
            if r.get("cross_step_gate_pinning") is not False:
                raise ValueError(f"Rerun the LLaMA CIM-TSP case with cold weight contexts: {r['request']}")
    return cases, reps

def report_estimate(hw, conditions):
    ae = hw.macro_area_efficiency()
    if ae is None:
        raise ValueError("Phase 2 requires a Macro area reference and a hardware clock")
    if (ae["reference"]["process_nm"], ae["target_clock_hz"]) != (conditions["process_nm"], conditions["clock_hz"]):
        raise ValueError("Macro AE and report must use the same process and target clock")
    return ae


def macro_execution_hash():
    # Cached timings only survive a change to area calibration, not geometry or scheduling.
    config = json.loads((ROOT / MACRO_CONFIG).read_bytes())
    config.pop("area_efficiency_reference", None)
    return sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def energy():
    components = ("mac_mj", "sram_mj", "hbm_mj", "other_dynamic_mj")
    data = []
    batches = (1, 8, 32, 64)
    for work in ("llama3_8b_ffn", "deepseek_r1_expert_ffn"):
        summaries = json.loads((DATA.parent/"energy"/work/"summary.json").read_bytes())
        rows = {}
        for summary in summaries:
            row = {**summary, **_csv_row(summary)}
            assert row["energy_status"] == "available" and row["clock_hz"] == 1e9
            assert row["decode_steps"] == row["active_chips"] == 1 and row["token_count"] == row["batch"]
            for key in components:
                row[key] = row[key + "_per_token"] * row["token_count"]
            assert math.isclose(sum(row[key] for key in components), row["dynamic_energy_mj"])
            row["effective_tops"] = row["logical_useful_ops"] / (row["elapsed_us"] * 1e6)
            assert math.isclose(row["effective_tops"] / row["average_dynamic_power_w"], row["effective_tops_per_w"])
            rows[row["architecture"], row["batch"]] = row
            data.append(row)
        assert set(rows) == {(arch, b) for arch in ARCH for b in batches}
    return data


def sow(point, chip_peak):
    hw = load_hardware("cim_tsp")
    profile = json.loads((ROOT / "configs/energy/profiles/cim_tsp.json").read_bytes())
    mac, = [c for c in profile["coefficients"] if c["boundary"] == "cim_mac" and c["action"] == "int8_mac"
            and c["unit"] == "pJ/MAC" and c["status"] == "available"]
    process = f"{profile['operating_point']['process_nm']} nm"
    clock = f"{profile['operating_point']['clock_hz']/1e9:g} GHz"
    estimate = report_estimate(hw, profile["operating_point"])
    macro_ae = f"{estimate['tops_per_mm2']:.1f}（Macro 折算）"
    return [
        ["CIM Cluster（单核）", process, clock,
         f"{hw.derived()['int8_tops_cluster_domain']['value']:g}", macro_ae, f"{2/mac['value']:.2f}"],
        ["CIM-TSP（16 核 Die）", process, clock,
         chip_peak, macro_ae, f"{point['effective_tops_per_w']:.3f}"],
    ], estimate


def collect_data(hbm_chips):
    cases, reps = load_cases(hbm_chips)
    specs, deployments = specs_and_deployment(hbm_chips)
    energies = energy()
    die_points = sorted((r for r in energies if r["architecture"] == "cim_tsp"
                         and r["workload"] == "llama3_8b_ffn"), key=lambda r: r["batch"])
    representative, = [r for r in die_points if r["batch"] == 8]
    chip_spec, = [row for row in specs if row[0] == "CIM-TSP"]
    targets, macro_ae = sow(representative, chip_spec[1])
    inputs = sorted(p for folder in ("hardware", "system", "models", "execution", "energy")
                    for p in (ROOT/"configs"/folder).rglob("*.json"))
    config_hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     for p in inputs}
    return dict(conditions={"process_nm": 12, "clock_hz": 10**9, "matrix_precision": "INT8",
                            "config_sha256_lf": config_hashes},
                chip_specs_columns=["architecture","int8_peak_tops","storage","storage_bandwidth","link_GB_per_s"],
                deployment_columns=["architecture","llama3_70b","deepseek_r1_layers_30_33","fabric"],
                sow_columns=["scope","process","clock","int8_peak_tops","ae_tops_per_mm2","ee_tops_per_w"],
                sow_ee_basis=["CIM array MAC dynamic energy", "single-chip LLaMA3-8B FFN dynamic energy at 8 tokens"],
                sow_macro_ae=macro_ae, macro_execution_sha256=macro_execution_hash(),
                sow_targets={"cluster_ae_min_exclusive_tops_per_mm2":2, "cluster_ee_min_exclusive_tops_per_w":20,
                             "die_output_tops":128, "die_ee_min_exclusive_tops_per_w":2},
                sow_working_point={k: representative[k] for k in
                                   ("architecture","workload","active_chips","batch","decode_steps","logical_useful_ops",
                                    "elapsed_us","dynamic_energy_mj","average_dynamic_power_w","effective_tops",
                                    "effective_tops_per_w")},
                chip_specs=specs,deployments=deployments,scan=list(cases.values()),
                ffn_energy=energies,representative=list(reps.values()),sow=targets)


def legend(fig, colors, names):
    handles = [Patch(facecolor=c, label=n) for c, n in zip(colors, names)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1.005),
               ncol=4, frameon=False, handlelength=1.1, handletextpad=.4, columnspacing=1.5)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE1E7", lw=.45)


def save(fig, path):
    fig.savefig(path, dpi=270, facecolor="white")
    plt.close(fig)


def latency(data, path):
    fig, axes = plt.subplots(2, 1, figsize=(6.25, 3.62))
    fig.subplots_adjust(left=.094, right=.985, top=.81, bottom=.14, hspace=.92)
    legend(fig, COLORS, NAMES)
    panels = (("(a)  LLaMA3-70B　整模单步 Decode", 1, 200),
              ("(b)  DeepSeek-R1　连续四层", .1, 50))
    for ax, model, (title, bottom, top) in zip(axes, MODELS, panels):
        rows = {(r["request"]["batch"], r["request"]["sequence_length"], r["architecture"]): r
                for r in data["scan"] if r["model"] == model}
        lengths = sorted({length for _, length, _ in rows})
        batches = sorted({batch for batch, _, _ in rows})
        if any(not bottom < r["ms_per_step"] < top for r in rows.values() if r["status"] == "ok"):
            raise ValueError(f"{model}: measured latency outside the plot range")
        ax.set_yscale("log")
        ax.set_ylim(bottom, top)
        ticks = [v for v in (.1, .5, 1, 5, 10, 50, 100, 200) if bottom <= v <= top]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.tick_params(axis="y", labelsize=6.6)
        positions, labels = [], []
        for group, batch in enumerate(batches):
            start = group * (len(lengths) + .85)
            for j, length in enumerate(lengths):
                x = start + j
                positions.append(x)
                labels.append(f"{length / 1024:g}K")
                for i, arch in enumerate(ARCH):
                    row = rows[batch, length, arch]
                    center = x + (i - 1.5) * .205
                    if row["status"] == "ok":
                        ax.bar(center, row["ms_per_step"] - bottom, bottom=bottom,
                               width=.195, color=COLORS[i])
                    elif row["status"] == "capacity_exceeded":
                        ax.plot(center, -.024, marker="x", color=COLORS[i], ms=3.4, mew=.8,
                                transform=ax.get_xaxis_transform(), clip_on=False)
                    else:
                        raise ValueError(f"Unexpected simulation status: {row['status']}")
            ax.text(start + (len(lengths) - 1) / 2, -.33, f"batch = {batch}", ha="center",
                    fontsize=7.4, transform=ax.get_xaxis_transform())
        ax.set_xlim(-.58, positions[-1] + .58)
        ax.set_xticks(positions, labels, fontsize=6.6)
        ax.tick_params(axis="x", pad=4)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=4)
        ax.set_ylabel("时延（ms）", fontsize=8)
        grid(ax)
    fig.text(.54, .008, "初始 KV 长度（1K = 1024 token）", ha="center", fontsize=7.6)
    save(fig, path)


def report_tables(main, appendix):
    def table(columns, rows):
        return {"columns": columns, "rows": rows}

    specs = []
    for name, peak, storage, bandwidth, link in main["chip_specs"]:
        _, rate, unit = bandwidth.split()
        assert unit == "TB/s"
        links = link.replace(" · ", "、").replace("PCIE", "PCIe").replace("ROCE", "RoCE")
        specs.append([name, peak, storage.replace(" + ", "、"), f"{float(rate):.2f}", links])
    scans, comparisons = [], []
    for model, name, workload in zip(MODELS, ("LLaMA3-70B", "DeepSeek-R1"),
                                     ("LLaMA 单步 Decode", "DeepSeek 四层")):
        requests = [r["request"] for r in main["scan"] if r["model"] == model]
        batches, lengths = ("、".join(map(str, sorted({r[k] for r in requests})))
                            for k in ("batch", "sequence_length"))
        reps = [{r["architecture"]: r for r in dataset["representative"] if r["model"] == model}
                for dataset in (appendix, main)]
        (batch, length), = {(r["request"]["batch"], r["request"]["sequence_length"])
                            for group in reps for r in group.values()}
        scans.append([name, batches, lengths, f"{batch}，{length}"])
        for arch, display in zip(ARCH[:2], NAMES[:2]):
            small, large = (g[arch]["ms_per_step"] for g in reps)
            comparisons.append([f"{workload}，KV {length}", display, f"{small:.3f}", f"{large:.3f}",
                                f"{(1 - large / small):.1%}"])
    points = sorted((r for r in main["ffn_energy"]
                     if r["architecture"] == "cim_tsp" and r["workload"] == "llama3_8b_ffn"),
                    key=lambda r: r["batch"])
    energy_rows = [[str(r["batch"]), f"{r['elapsed_us']:.3f}", f"{r['effective_tops']:.2f}",
                    f"{r['average_dynamic_power_w']:.2f}", f"{r['effective_tops_per_w']:.3f}"]
                   for r in points]
    return {
        "2-1": table(["架构", "INT8 峰值（TOPS）", "主要存储", "存储带宽（TB/s）", "单向互连（GB/s）"], specs),
        "2-2": table(["架构", "LLaMA3-70B（80 层）", "DeepSeek-R1（连续四层）", "部署组织"], main["deployments"]),
        "2-3": table(["模型", "batch", "初始 KV 长度（token）", "代表点（batch，KV）"], scans),
        "5-1": table(["输入 token 数", "执行时间（µs）", "有效算力（TOPS）", "平均动态功耗（W）",
                      "动态能效（TOPS/W）"], energy_rows),
        "6-1": table(["评估对象", "工艺", "频率", "INT8 峰值（TOPS）", "AE（TOPS/mm²）",
                      "EE（TOPS/W）"], main["sow"]),
        "A-1": table(["工作负载", "架构", "8 片时延（ms）", "64 片时延（ms）", "降幅"], comparisons),
    }


def breakdown(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.21))
    fig.subplots_adjust(left=.085, right=.991, top=.72, bottom=.20, wspace=.31)
    colors = ("#365A82", "#428478", "#9084A4", "#BF854E")
    legend(fig, colors, ("Attention", "FFN / MoE", "其余算子", "片间通信"))
    rows = {(r["model"], r["architecture"]): r for r in data["representative"]}
    for ax, model, label in zip(axes, MODELS, ("(a)  LLaMA3-70B", "(b)  DeepSeek-R1")):
        totals = []
        for i, arch in enumerate(ARCH):
            row = rows[model, arch]
            parts = Counter()
            for sample in row["samples"]:
                for key, value in sample["breakdown_ms"].items():
                    domain, operator = key.split("/", 1)
                    if domain == "network":
                        group = "network"
                    elif domain in ("compute", "memory", "control"):
                        group = operator if operator in ("attention", "ffn") else "other"
                    else:
                        raise ValueError(f"Unknown latency component {key}")
                    parts[group] += value / len(row["samples"])
            total = 0
            for group, color in zip(("attention", "ffn", "other", "network"), colors):
                ax.bar(i, parts[group], bottom=total, width=.55, color=color)
                total += parts[group]
            assert math.isclose(total, row["ms_per_step"])
            totals.append(total)
        peak = max(totals)
        for i, total in enumerate(totals):
            ax.text(i, total + peak * .025, f"{total:.3f}", ha="center", fontsize=7.6)
        ax.set_ylim(0, peak * 1.24)
        ax.set_ylabel("时延（ms）")
        ax.set_xticks(range(4), ("Ascend", "TPU", "TSP", "CIM-TSP"), fontsize=8)
        length, = {rows[model, arch]["request"]["sequence_length"] for arch in ARCH}
        ax.set_title(f"{label}　KV = {length}", fontsize=9, fontweight="bold", loc="left", pad=4)
        grid(ax)
    save(fig, path)


def ffn_energy_plot(data, path):
    fig, axes = plt.subplots(2, 1, figsize=(6.25, 3.08))
    fig.subplots_adjust(left=.11, right=.985, top=.80, bottom=.12, hspace=.78)
    colors = ("#335578", "#68A398", "#B97C42", "#9B8AA8")
    legend(fig, colors, ("MAC / CIM 计算", "片内存储及其通路", "HBM", "其他动态项"))
    rows = {(r["architecture"], r["batch"], r["workload"]): r for r in data["ffn_energy"]}
    panels = (("llama3_8b_ffn", "(a)  LLaMA3-8B 单层 FFN"),
              ("deepseek_r1_expert_ffn", "(b)  DeepSeek-R1 单个专家 FFN"))
    for ax, (workload, title) in zip(axes, panels):
        values = []
        batches = sorted({b for _, b, w in rows if w == workload})
        for j, batch in enumerate(batches):
            for i, arch in enumerate(ARCH):
                row = rows[arch, batch, workload]
                x = j + (i - 1.5) * .21
                total = 0
                for key, color in zip(("mac_mj", "sram_mj", "hbm_mj", "other_dynamic_mj"), colors):
                    ax.bar(x, row[key], bottom=total, width=.17, color=color)
                    total += row[key]
                assert math.isclose(total, row["dynamic_energy_mj"])
                values.append((x, total))
        peak = max(total for _, total in values)
        for x, total in values:
            ax.text(x, total + peak * .012, f"{total:.2f}", fontsize=6.4, ha="center")
        ax.set_ylim(0, peak * 1.26)
        ax.set_xlim(-.52, len(batches) - .48)
        ax.set_xticks(range(len(batches)), [str(b) for b in batches])
        ax.set_ylabel("能量（mJ）")
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", pad=4)
        grid(ax)
    fig.text(.55, .008, "每次调用的 token 数（每组从左到右为 Ascend、TPU、TSP、CIM-TSP）",
             ha="center", fontsize=7.2)
    save(fig, path)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-data", action="store_true",
                        help="redraw from the two checked-in JSON datasets without running simulations")
    parser.add_argument("--ascend-tpu-chips", type=int, choices=(8, 64),
                        help="rebuild a single deployment (default: both)")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    variants = (args.ascend_tpu_chips,) if args.ascend_tpu_chips else (64, 8)
    setup(out)
    for chips in variants:
        name = f"figure-data-{chips}.json"
        data = json.loads((OUT / name).read_bytes()) if args.from_data else collect_data(chips)
        if not args.from_data or out.resolve() != OUT:
            write_json(out / name, data)
        if chips == 64:
            simulator_architecture(out)
        with plt.rc_context({"font.size": 8, "text.color": "#233853", "axes.labelcolor": "#233853",
                             "xtick.color": "#384550", "ytick.color": "#384550", "axes.edgecolor": "#BAC7D1",
                             "axes.linewidth": .6, "xtick.major.size": 0, "ytick.major.size": 2.4}):
            latency(data, out / f"latency-{chips}.png")
            breakdown(data, out / f"breakdown-{chips}.png")
            if chips == 64:
                ffn_energy_plot(data, out / "ffn-energy.png")
    files = [out / f"figure-data-{chips}.json" for chips in (64, 8)]
    if all(path.is_file() for path in files):
        write_json(out / "table-data.json", report_tables(*(json.loads(p.read_bytes()) for p in files)))
    print(out.resolve())


if __name__ == "__main__":
    main()

