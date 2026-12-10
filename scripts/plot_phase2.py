"""Build the six ordered report exhibits from completed phase2_cases.py and single-chip runs."""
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
from matplotlib.ticker import LogLocator, NullLocator, StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.phase2_cases import BATCHES, DATA, KV_LENGTHS, case_directory
from scripts import phase2_ae
from scripts.run_single_chip_energy import _csv_row
from src.models.chip import load_hardware
from src.models.config import load_model
from src.models.deepseek_placement import recommended_stages
from src.system.placement import high_compute_stages
from src.system.topology import load_config

OUT = ROOT / "deliverables" / "phase2" / "figures"
ARCH = ("ascend", "tpu", "tsp", "cim_tsp")
NAMES = ("Ascend 910", "TPU v4", "TSP", "CIM-TSP")
MODELS = ("llama3_70b", "deepseek_r1")
COLORS = ("#44638c", "#a6673b", "#348477", "#674a85")
INK = "#172d3a"
GRID = "#d9e1e4"
FILES = {3: "03-decode-latency", 4: "04-ffn-energy", 5: "05-latency-breakdown"}
TITLES = ("四种架构的单芯片规格", "两种模型的多片部署配置", "不同批量与上下文长度下的执行时延",
          "四种架构执行代表性 FFN 的单片动态能耗", "代表性工作点的系统时延分解", "SOW 验收指标对照")
TIME_LABELS = {"llama3_70b": "单步 Decode 时延（ms）", "deepseek_r1": "四层执行时延（ms）"}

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

def save(fig, i, out=OUT):
    fig.savefig(out / (FILES[i] + ".png"), dpi=165, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)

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

def title(fig, number, suffix=""):
    kind = "表" if number in (1, 2, 6) else "图"
    fig.suptitle(f"{kind} {number}　{TITLES[number-1]}{suffix}", x=.055, y=.98, ha="left",
                 fontsize=19, fontweight="bold")

def markdown_table(headers, rows):
    return ["| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *rows)]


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

def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)

def latency(cases, out=OUT, suffix=""):
    fig, axs = plt.subplots(2,1,figsize=(13.5,7.5))
    fig.subplots_adjust(left=.075,right=.985,top=.82,bottom=.13,hspace=.6)
    title(fig,3,suffix)
    handles = [Patch(color=c,label=n) for c,n in zip(COLORS,NAMES)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.925),ncol=4,frameon=False)
    # Use matching limits for each model in the 8- and 64-chip reports.
    reference_limits = {"llama3_70b": (1, 200), "deepseek_r1": (.1, 50)}
    for ax, model, label in zip(axs,MODELS,("(a)　LLaMA3-70B 整模 Decode · 80 层","(b)　DeepSeek-R1 · 连续四层")):
        lengths = KV_LENGTHS[model]
        groups = np.arange(len(BATCHES))[:, None] * (len(lengths) + .46) + np.arange(len(lengths))
        x = groups.ravel()
        ax.set_title(label,loc="left",fontsize=12,fontweight="bold")
        style(ax)
        times = [r["ms_per_step"] for (m, _, _, _), r in cases.items() if m == model and r["status"] == "ok"]
        lower, upper = reference_limits[model]
        if times:
            lower = min(lower, 10 ** math.floor(math.log10(min(times) * .95)))
            upper = max(upper, max(times) * 1.08)
        ax.set_yscale("log", base=10)
        ax.set_ylim(lower, upper)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=32))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        for j, arch in enumerate(ARCH):
            rs = [cases[model,arch,b,n] for b in BATCHES for n in lengths]
            xpos = x + (j-1.5)*.198
            valid = np.array([r["status"] == "ok" for r in rs])
            heights = [r["ms_per_step"] - lower for r in rs if r["status"] == "ok"]
            ax.bar(xpos[valid], heights, bottom=lower, width=.18, color=COLORS[j])
            ax.plot(xpos[~valid], np.full((~valid).sum(), -.035), transform=ax.get_xaxis_transform(),
                    marker="x", linestyle="none", color=COLORS[j], markersize=6, clip_on=False)
        ax.set_xticks(x, [str(n) for b in BATCHES for n in lengths], fontsize=8)
        ax.tick_params(axis="x", pad=13)
        for b,group in zip(BATCHES, groups):
            ax.text(group.mean(),-.24,f"batch = {b}",ha="center",
                    transform=ax.get_xaxis_transform(),fontsize=9)
        ax.set_ylabel(TIME_LABELS[model])
        ax.set_xlim(-.65,x[-1]+.65)
    fig.text(.075,.014,"横轴为初始 KV 长度（token），纵轴为对数刻度（底数 10）。每点取连续两次执行的平均时延，DeepSeek 再对 16 条配对路由取均值。轴下 × 表示容量超限。",fontsize=9)
    save(fig,3,out)

def energy(out=OUT):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.subplots_adjust(left=.075, right=.98, top=.80, bottom=.20, wspace=.23)
    title(fig, 4)
    components = ("mac_mj", "sram_mj", "hbm_mj", "other_dynamic_mj")
    palette = ("#44638c", "#73a99e", "#c98345", "#aa94b8")
    handles = [Patch(color=c, label=n) for c, n in zip(palette, ("MAC / CIM 计算", "SRAM / 片内存储通路", "HBM", "其他动态项"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, frameon=False)
    panels = (
        ("llama3_8b_ffn", "(a)　LLaMA3-8B 单层 FFN", "一次送入该 FFN 的 token 数"),
        ("deepseek_r1_expert_ffn", "(b)　DeepSeek-R1 单个专家 FFN", "一次送达该专家的 token 数"),
    )
    data = []
    batches = (1, 8, 32, 64)
    for ax, (work, name, xlabel) in zip(axes, panels):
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
        peak = max(row["dynamic_energy_mj"] for row in rows.values())
        ax.set_ylim(0, peak * 1.10)
        x = np.arange(len(batches))
        for j, arch in enumerate(ARCH):
            centers = x + (j-1.5)*.21
            bottom = np.zeros(len(batches))
            for component, color in zip(components, palette):
                values = np.array([rows[arch, b][component] for b in batches])
                ax.bar(centers, values, bottom=bottom, width=.185, color=color)
                bottom += values
            for center, b in zip(centers, batches):
                total = rows[arch, b]["dynamic_energy_mj"]
                label = f"{total:.2f}" if total >= 1 else f"{total:.3f}"
                ax.annotate(label, (center, total), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
        style(ax)
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(x, [str(b) for b in batches])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("整批 FFN 动态能量（mJ）")
    fig.text(.075, .055, "每组从左到右为 Ascend 910、TPU v4、TSP、CIM-TSP。柱顶数字为整批输入调用一次 FFN 的动态总能量。12 nm、1 GHz、INT8。", fontsize=9)
    save(fig, 4, out)
    return data


def breakdown(reps, out=OUT, suffix=""):
    fig, axs = plt.subplots(1, 2, figsize=(13.2, 6.0))
    title(fig, 5, suffix)
    fig.subplots_adjust(left=.07, right=.98, top=.83, bottom=.25, wspace=.26)
    categories = (("attention", "Attention", "#497899"), ("ffn", "FFN / MoE", "#337b67"),
                  ("other", "其余算子", "#806d98"), ("network", "片间通信", "#c78450"))
    for ax, model, subtitle in zip(axs, MODELS, ("(a)　LLaMA3-70B 整模 Decode · KV 4K", "(b)　DeepSeek-R1 连续四层 · KV 128K")):
        totals = np.zeros(len(ARCH))
        for index, arch in enumerate(ARCH):
            samples = reps[model, arch]["samples"]
            parts = Counter()
            for sample in samples:
                for key, value in sample["breakdown_ms"].items():
                    if key.startswith("network/"):
                        group = "network"
                    elif key == "pipeline":
                        raise ValueError(f"Rerun {model}/{arch} with --breakdown to attribute control cycles to operators")
                    else:
                        mode, op = key.split("/", 1)
                        if mode not in ("compute", "memory", "control"):
                            raise ValueError(f"Unknown latency component {key}")
                        group = op if op in ("attention", "ffn") else "other"
                    parts[group] += value / len(samples)
            for group, _, color in categories:
                value = parts[group]
                ax.bar(index, value, bottom=totals[index], color=color, width=.55)
                totals[index] += value
            assert math.isclose(totals[index], reps[model, arch]["ms_per_step"])
        style(ax)
        ax.set_xticks(np.arange(4), NAMES)
        ax.set_ylabel(TIME_LABELS[model])
        ax.set_ylim(0, max(totals)*1.15)
        for i, total in enumerate(totals):
            ax.text(i, total+.02*max(totals), f"{total:.3f}", ha="center")
        ax.set_title(subtitle, loc="left", fontsize=12, fontweight="bold")
    handles = [Patch(facecolor=color, label=name) for _, name, color in categories]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.105), ncol=len(categories), frameon=False)
    fig.text(.07,.060,"算子时延含计算、未隐藏的搬运等待和片内流水控制。片间通信含 TP、PP、专家通信及共享端口等待。", fontsize=9)
    fig.text(.07,.022,"batch = 1，时延取连续两次执行的均值。DeepSeek 再对 16 条配对路由轨迹等权平均。", fontsize=9)
    save(fig,5,out)

def sow(point, chip_peak):
    hw = load_hardware("cim_tsp")
    profile = json.loads((ROOT / "configs/energy/profiles/cim_tsp.json").read_bytes())
    mac, = [c for c in profile["coefficients"] if c["boundary"] == "cim_mac" and c["action"] == "int8_mac"
            and c["unit"] == "pJ/MAC" and c["status"] == "available"]
    process = f"{profile['operating_point']['process_nm']} nm"
    clock = f"{profile['operating_point']['clock_hz']/1e9:g} GHz"
    estimate = phase2_ae.report_estimate(hw, profile["operating_point"])
    macro_ae = phase2_ae.cell(estimate)
    return [
        ["CIM Cluster（单核）", process, clock,
         f"{hw.derived()['int8_tops_cluster_domain']['value']:g}", macro_ae, f"{2/mac['value']:.2f}"],
        ["CIM-TSP（16 核 Die）", process, clock,
         chip_peak, macro_ae, f"{point['effective_tops_per_w']:.3f}"],
    ], estimate


def write_exhibit_summary(article, out, filename):
    """Write the generated summary next to the authored report."""
    report = out.parent / filename
    current = article.replace("](../../../", "](../../").replace("](figure-data.json)", f"]({out.name}/figure-data.json)")
    for name in FILES.values():
        current = current.replace(f"]({name}.png)", f"]({out.name}/{name}.png)")
    report.write_text(f"{current.rstrip()}\n\n[绘图复现命令]({out.name}/README.md#复现)\n", encoding="utf-8")


def main(hbm_chips=64):
    variant = "-8chip" if hbm_chips == 8 else ""
    suffix = "（Ascend、TPU 各 8 片）" if variant else ""
    chip_arg = f" --ascend-tpu-chips {hbm_chips}" if variant else ""
    out = OUT.with_name("figures" + variant)
    setup(out)
    cases,reps=load_cases(hbm_chips)
    specs,deployments=specs_and_deployment(hbm_chips)
    latency(cases, out, suffix)
    energies=energy(out)
    breakdown(reps, out, suffix)
    die_points = sorted((r for r in energies if r["architecture"] == "cim_tsp"
                         and r["workload"] == "llama3_8b_ffn"), key=lambda r: r["batch"])
    representative, = [r for r in die_points if r["batch"] == 8]
    chip_spec, = [row for row in specs if row[0] == "CIM-TSP"]
    targets, macro_ae = sow(representative, chip_spec[1])
    inputs = sorted(p for folder in ("hardware", "system", "models", "execution", "energy")
                    for p in (ROOT/"configs"/folder).rglob("*.json"))
    config_hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     for p in inputs}
    data = dict(conditions={"process_nm": 12, "clock_hz": 10**9, "matrix_precision": "INT8",
                            "config_sha256_lf": config_hashes},
                chip_specs_columns=["architecture","int8_peak_tops","storage","storage_bandwidth","link_GB_per_s"],
                deployment_columns=["architecture","llama3_70b","deepseek_r1_layers_30_33","fabric"],
                sow_columns=["scope","process","clock","int8_peak_tops","ae_tops_per_mm2","ee_tops_per_w"],
                sow_ee_basis=["CIM array MAC dynamic energy", "single-chip LLaMA3-8B FFN dynamic energy at 8 tokens"],
                sow_macro_ae=macro_ae, macro_execution_sha256=phase2_ae.macro_execution_hash(),
                sow_targets={"cluster_ae_min_exclusive_tops_per_mm2":2, "cluster_ee_min_exclusive_tops_per_w":20,
                             "die_output_tops":128, "die_ee_min_exclusive_tops_per_w":2},
                sow_working_point={k: representative[k] for k in
                                   ("architecture","workload","active_chips","batch","decode_steps","logical_useful_ops",
                                    "elapsed_us","dynamic_energy_mj","average_dynamic_power_w","effective_tops",
                                    "effective_tops_per_w")},
                chip_specs=specs,deployments=deployments,scan=list(cases.values()),
                ffn_energy=energies,representative=list(reps.values()),sow=targets)
    (out/"figure-data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    counts=Counter(r["status"] for r in cases.values())
    llama_lengths, deepseek_lengths = ("、".join(map(str, KV_LENGTHS[m])) for m in MODELS)
    differences_us = []
    for n in KV_LENGTHS["deepseek_r1"]:
        native, cim = (cases["deepseek_r1", a, 1, n]["ms_per_step"] for a in ("tsp", "cim_tsp"))
        differences_us.append(f"{(cim - native) * 1000:+.2f}")
    long_native, long_cim = (reps["deepseek_r1",a]["ms_per_step"] for a in ("tsp","cim_tsp"))
    llama_native, llama_cim = (reps["llama3_70b", a]["ms_per_step"] for a in ("tsp", "cim_tsp"))
    llama_pairs = [(cases["llama3_70b", "tsp", b, n], cases["llama3_70b", "cim_tsp", b, n])
                   for b in BATCHES for n in KV_LENGTHS["llama3_70b"]]
    llama_deltas = [cim["ms_per_step"] - native["ms_per_step"] for native, cim in llama_pairs
                    if native["status"] == cim["status"] == "ok"]
    tables = {
        1: markdown_table(["架构","INT8 峰值（TOPS）","主要存储","存储带宽","单向互连（GB/s）"], specs),
        2: markdown_table(["架构","LLaMA3-70B · 80 层","DeepSeek-R1 · 第 30–33 层","部署组织"], deployments),
        6: markdown_table(["评估对象","工艺","频率","INT8 峰值（TOPS）","AE（TOPS/mm²）","EE（TOPS/W）"], targets),
    }
    notes = [
        "INT8 峰值按 1 MAC = 2 ops 折算并取整。MEM 带宽取独立读、写通路的合计。HBM 使用参考配置的接口带宽。CIM-TSP 的权重 SRAM 专供阵列驻留权重。",
        f"PP 表示流水级数，TP 表示张量并行片数（DeepSeek 中为注意力片数），EP 表示专家组数，ETP 表示每组片数。Ascend 和 TPU 的注意力与专家复用同一批 {hbm_chips} 片。两种 TSP 每级分别为注意力和专家配片，括号内的加号表示两者片数相加。LLaMA 整模 Decode 覆盖全部 80 个 Decoder 层，省略词嵌入、末端归一化和词表投影。",
        f"两个模型的 batch 均取 {'、'.join(map(str, BATCHES))}。LLaMA 的初始 KV 长度取 {llama_lengths} token，DeepSeek 取 {deepseek_lengths} token。"
        f"纵轴采用以 10 为底的对数刻度，柱顶对应实际时延（ms）。{len(cases)} 个工作点中，{counts['ok']} 个得到时延，{counts['capacity_exceeded']} 个超出固定部署容量，在横轴下方以 × 标出。\n\n"
        "CIM-TSP 执行 LLaMA 时，模型权重存放在片上 MEM。每次矩阵运算从空的阵列权重槽开始，四个槽在该次运算内轮换和复用。每个 Decode 步都从 MEM 重新装载 FFN gate 权重。"
        f"两种 TSP 均能运行的 {len(llama_deltas)} 个 LLaMA 工作点中，CIM-TSP 有 {sum(delta < 0 for delta in llama_deltas)} 个工作点时延更低。\n\n"
        f"DeepSeek 在 batch = 1 时，按 KV 从短到长排列，CIM-TSP 相对 TSP 的四层时延差（CIM-TSP 减 TSP）依次为 {'、'.join(differences_us)} µs。"
        f"在图 5 的 KV = 131072 代表点，TSP 和 CIM-TSP 分别为 {long_native:.3f} 和 {long_cim:.3f} ms。",
        "LLaMA3-8B 单层 FFN 的隐藏维和中间维分别为 4096、14336，DeepSeek-R1 单专家为 7168、2048。横轴分别表示一次送入该 FFN 和一次送达该专家的 token 数。纵轴为一次 SwiGLU FFN 调用处理这批输入的动态总能量（mJ），包含 gate、up、激活和 down 投影。柱顶数字给出整批调用的实际总值。",
        f"LLaMA 在 batch = 1、初始 KV = 4096 时，TSP 和 CIM-TSP 的整模单步 Decode 时延分别为 {llama_native:.3f} 和 {llama_cim:.3f} ms。DeepSeek 统计连续四层执行一次。"
        "图中按关键路径分为 Attention、FFN / MoE、其余算子和片间通信。每个算子计入自身的计算、未隐藏的搬运等待和片内流水控制时间。"
        "例如，QK 的流水填充计入 Attention，FFN 投影的权重切换计入 FFN / MoE，归一化和残差的耗时计入其余算子。"
        "片间通信包含 TP 归约、PP 传输、专家分派与返回、结果广播，以及通信占用共享端口导致本地算子延迟启动的等待。每段关键路径时间只计一次。",
        "单个独立 Cluster 任务域对应一核。单核与整片的 TOPS 均为 INT8 理论峰值，整片取整方式与表 1 一致。单核 EE 采用阵列 MAC 动态口径，按每 MAC 的 2 个操作除以动作能量换算，覆盖阵列内部计算。整片 EE 采用单片执行 8-token LLaMA3-8B FFN 的有效运算数除以整段 FFN 的动态能量，包含已建模的存储与搬运。\n\n"
        "SOW 目标为单核 AE > 2 TOPS/mm²、单核 EE > 20 TOPS/W、16 核 Die 输出算力 128 TOPS、Die EE > 2 TOPS/W。"
        f"上述 FFN 工作点的有效输出为 {representative['effective_tops']:.2f} TOPS，平均动态功耗为 {representative['average_dynamic_power_w']:.2f} W。"
        "[单片指标计算](../../../src/models/single_chip_energy.py) · [CIM 能耗系数](../../../configs/energy/profiles/cim_tsp.json)",
    ]
    notes[5] = phase2_ae.note_block(macro_ae) + "\n\n" + notes[5]
    if hbm_chips == 8:
        eight_chip_scan = [r for r in cases.values() if r["architecture"] in ("ascend","tpu")]
        completed = sum(r["status"] == "ok" for r in eight_chip_scan)
        notes[2] += f"\n\nAscend 910 与 TPU v4 各使用 8 片，两者合计 {len(eight_chip_scan)} 个扫描点，其中 {completed} 个通过容量检查并取得时延。"
        llama_ascend, llama_tpu = (reps["llama3_70b",a]["ms_per_step"] for a in ("ascend","tpu"))
        ds_ascend, ds_tpu = (reps["deepseek_r1",a]["ms_per_step"] for a in ("ascend","tpu"))
        notes[4] += (f"\n\n在上述代表点，8 片 Ascend 910 和 8 片 TPU v4 的 LLaMA 整模单步 Decode 时延分别为 "
                     f"{llama_ascend:.3f} 和 {llama_tpu:.3f} ms，DeepSeek 连续四层执行时延分别为 "
                     f"{ds_ascend:.3f} 和 {ds_tpu:.3f} ms。")
    md = [f"# 自动生成的图表摘要（Ascend、TPU 各 {hbm_chips} 片）", "",
          "四种架构统一到 12 nm、1 GHz，矩阵计算采用 INT8。系统时延由多片部署仿真给出，FFN 能耗采用单片动态口径。", ""]
    for i, (name, note) in enumerate(zip(TITLES, notes), 1):
        kind = "表" if i in tables else "图"
        md.extend([f"## {kind} {i}　{name}", ""])
        md.extend(tables[i] if i in tables else [f"![{name}]({FILES[i]}.png)"])
        md.extend(["", note, ""])
        if i == 4:
            md.extend(["Ascend、TPU 和原生 TSP 的数字 MAC 按 0.209232 pJ/MAC 计费，约合 9.56 TOPS/W。"
                       "CIM 阵列的 MAC 动作从 7 nm 参考按 √(12/7) 缩放至 0.086423 pJ/MAC，约合 23.14 TOPS/W。"
                       "Ascend 和 TPU 的计费 MAC 数剔除 M 维填充，CIM-TSP 计入权重流传输。FFN 动态能量汇总各类已建模动作，静态与漏电功耗未计入。"
                       "[PR #13](https://github.com/pku-pacific-lab-team/huawei_dfp/pull/13) · [动作计费映射](../../../configs/energy/action_mapping.json)", "",
                       "单片 CIM-TSP 执行 LLaMA3-8B FFN 的四档输入规模如下，其中 8-token 工作点用于表 6 的整片动态能效。", ""])
            rows = [[str(r["batch"]), f"{r['elapsed_us']:.3f}", f"{r['effective_tops']:.2f}",
                     f"{r['average_dynamic_power_w']:.2f}", f"{r['effective_tops_per_w']:.3f}"] for r in die_points]
            md.extend(markdown_table(["送入 FFN 的 token 数","执行时间（μs）","有效算力（TOPS）","平均动态功耗（W）","动态能效（TOPS/W）"], rows))
            md.append("")
    md.extend(["[逐点数据、动态能耗分项、时延分项与容量记录](figure-data.json)", ""])
    write_exhibit_summary("\n".join(md), out, f"dfp-system-evaluation{variant}.md")
    md.extend([
               "## 复现", "", "在工程根目录用 PowerShell 运行以下命令。绘图依赖 Matplotlib、NumPy 和中文字体。硬件、网络和动态能耗分别使用 [硬件配置](../../../configs/hardware/)、[互连配置](../../../configs/system/) 和 [能耗系数](../../../configs/energy/profiles/)。", "",
               "```powershell",
               "foreach ($arch in 'ascend','tpu','tsp','cim_tsp') {",
               "    python scripts/phase2_cases.py $arch llama3_70b" + chip_arg,
               "    python scripts/phase2_cases.py $arch deepseek_r1" + chip_arg,
               "    python scripts/phase2_cases.py $arch llama3_70b --batch 1 --length 4096 --breakdown" + chip_arg,
               "    python scripts/phase2_cases.py $arch deepseek_r1 --batch 1 --length 131072 --breakdown" + chip_arg,
               "}",
               "foreach ($workload in 'llama3_8b_ffn','deepseek_r1_expert_ffn') {",
               "    python scripts/run_single_chip_energy.py --workload $workload --batches 1 8 32 64",
               "}",
               "python scripts/plot_phase2.py" + chip_arg, "```", "",
               "仅更新表 6 的 Macro 面效时，在工程根目录运行 `python scripts/phase2_ae.py` 即可复用已保存的逐点数据。"
               "如需同步现有 Word 交付件，使用安装了 python-docx 的 Python，并追加 `--docx \"交付件的完整路径.docx\"`。", ""])
    (out/"README.md").write_text("\n".join(md),encoding="utf-8")
    if hbm_chips == 64:
        simulator_architecture(out.parent / "report-figures")
        phase2_ae.update_markdown(phase2_ae.DELIVERY, macro_ae)
    print(out)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascend-tpu-chips", type=int, choices=(8, 64), default=64)
    main(parser.parse_args().ascend_tpu_chips)

