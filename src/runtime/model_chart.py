"""System latency charts for the six Decode simulators."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from math import ceil, floor, isfinite, log10
from xml.sax.saxutils import escape


ARCHITECTURES = {
    "ascend": "Ascend",
    "tpu": "TPU",
    "a100": "A100",
    "h100": "H100",
    "tsp": "TSP",
    "cim_tsp": "CIM-TSP",
}
MODELS = {"llama3_70b": ("LLaMA3-70B", "#2465a8"), "deepseek_r1": ("DeepSeek-R1", "#c45c21")}


def latency_axis(values_us):
    """Use powers of ten in milliseconds and leave room for the value labels."""
    values = [v / 1000 for v in values_us if v is not None]
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("System latency must be nonnegative and finite")
    positive = [v for v in values if v > 0]
    if not positive:
        return 0, 1
    return floor(log10(min(positive) / 1.15)), ceil(log10(max(positive) * 1.15))


def system_latency_svg(rows, *, estimates=None, layers=None, axis=None, run_ids=()):
    """Plot system replay times. In the comparison, the outlined bars are layer-scaled estimates."""
    scope = rows[0]["scope"]
    comparison = estimates is not None
    times = {(r["architecture"], r["model"]): r["system_us_per_step"] for r in rows}
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    arches = [a for a in ARCHITECTURES if any(r["architecture"] == a for r in rows)]
    values = list(times.values()) + (list(estimates.values()) if comparison else [])
    low, high = axis or latency_axis(values)
    top, bottom = 174, 465
    def y(exponent):
        return bottom - (exponent - low) * (bottom - top) / (high - low)

    scope_name = "Backbone" if scope == "backbone" else "整模"
    title = "Backbone 按层外推与整模回放" if comparison else f"{scope_name} Decode 系统时延"
    tile_modes = {row.get("auto_tile") for row in rows}
    if tile_modes == {True}:
        title += " · 自动分块"
    elif tile_modes == {False}:
        title += " · 固定分块"
    elif tile_modes == {False, True}:
        title += " · 混合分块设置"
    subtitle = ("外推值 = Backbone 每步系统时延 × 整模层数 / Backbone 层数" if comparison
                else "Decode 关键路径 · 含片内计算与片间通信")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="550" viewBox="0 0 1160 550" role="img">',
        f'<title>{title}</title><desc>{subtitle}。单位为毫秒每步。</desc>',
        f'<metadata>{escape(", ".join(run_ids))}</metadata>',
        '<rect width="1160" height="550" fill="white"/>',
        '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#182e40">',
        f'<text x="42" y="49" font-size="29" font-weight="600">{title}</text>',
        f'<text x="43" y="82" font-size="16">{subtitle}</text>',
        '<text x="43" y="129" font-size="15">平均时延（ms/步，对数刻度）</text>',
    ]
    def legend(x, label, fill, stroke):
        svg.extend([f'<rect x="{x}" y="66" width="16" height="16" rx="2" fill="{fill}" stroke="{stroke}"/>',
                    f'<text x="{x+24}" y="80" font-size="16">{label}</text>'])

    if comparison:
        legend(800, "按层外推", "white", "#485d70")
        legend(966, "整模回放", "#485d70", "#485d70")
    else:
        for i, model in enumerate(models):
            name, color = MODELS[model]
            legend(745 + i * 185, name, color, color)
    for exponent in range(low, high + 1):
        row_y = y(exponent)
        svg.extend([f'<line x1="86" x2="1128" y1="{row_y:.2f}" y2="{row_y:.2f}" stroke="#dbe3ea"/>',
                    f'<text x="74" y="{row_y+5:.2f}" text-anchor="end" font-size="14">10'
                    f'<tspan dy="-6" font-size="10">{exponent}</tspan></text>'])

    def bar(x, width, arch, model, value, series):
        color = MODELS[model][1]
        row_y = y(log10(value / 1000)) if value else bottom
        label = "缺参" if value is None else f"{value/1000:,.3f}"
        if value is not None:
            fill = "white" if series == "extrapolated" else color
            svg.append(f'<rect class="bar" data-arch="{arch}" data-model="{model}" data-series="{series}" '
                       f'data-us-per-step="{value}" x="{x-width/2:.2f}" y="{row_y:.2f}" width="{width}" '
                       f'height="{bottom-row_y:.2f}" fill="{fill}" stroke="{color}" stroke-width="1.5">'
                       f'<title>{ARCHITECTURES[arch]} · {MODELS[model][0]} · {label} ms/步</title></rect>')
        svg.append(f'<text x="{x:.2f}" y="{row_y-8:.2f}" text-anchor="middle" font-size="13">{label}</text>')

    left, right = 92, 1128
    panels = models if comparison else [None]
    for panel, panel_model in enumerate(panels):
        panel_width = (right-left) / len(panels)
        x0 = left + panel * panel_width
        if comparison:
            bb, full = layers[panel_model]
            name, color = MODELS[panel_model]
            svg.append(f'<text x="{x0+panel_width/2:.2f}" y="151" text-anchor="middle" fill="{color}" '
                       f'font-size="17" font-weight="600">{name} · {full}/{bb} = {full/bb:g}×</text>')
        for group, arch in enumerate(arches):
            center = x0 + (group + 0.5) * panel_width / len(arches)
            svg.append(f'<text x="{center:.2f}" y="495" text-anchor="middle" font-size="17" '
                       f'font-weight="600">{ARCHITECTURES[arch]}</text>')
            if comparison:
                key = arch, panel_model
                bar(center-30, 40, *key, estimates[key], "extrapolated")
                bar(center+30, 40, *key, times[key], "full")
            else:
                for i, model in enumerate(models):
                    if (arch, model) in times:
                        x = center + (i - (len(models)-1)/2) * 100
                        bar(x, 72, arch, model, times[arch, model], scope)
    foot = ("外推沿用主体层的分片与通信开销；整模回放采用各自的完整分片与输入输出端点。"
            if comparison else "通信时延采用配置中的链路带宽、启动和传播参数。")
    if any(row.get("route_sample_count") or row.get("spread_sample_count") for row in rows):
        foot = "DeepSeek 回放时延取 16 条专家路由的等权平均值。"
        if "llama3_70b" in models:
            foot += "LLaMA 取单次回放时延。"
    svg.append(f'<text x="43" y="533" font-size="14" fill="#485d70">{foot}</text></g></svg>')
    return "\n".join(svg) + "\n"


def system_latency_charts(backbone, full, layers, runs):
    """Render both measured scopes and the layer-scaled comparison on one axis."""
    estimates = {}
    for row in backbone:
        model = row["model"]
        value = row["system_us_per_step"]
        sampled, total = layers[model]
        estimates[row["architecture"], model] = None if value is None else value * (total / sampled)
    axis = latency_axis([row["system_us_per_step"] for row in backbone + full] + list(estimates.values()))
    return {
        "model_latency_backbone.svg": system_latency_svg(backbone, axis=axis, run_ids=runs[:1]),
        "model_latency_full.svg": system_latency_svg(full, axis=axis, run_ids=runs[1:]),
        "model_latency_extrapolated_vs_full.svg": system_latency_svg(
            full, estimates=estimates, layers=layers, axis=axis, run_ids=runs),
    }


def report_filename(arch, model, mode, backbone, auto_tile):
    scope = "_backbone" if backbone else ""
    tile = "_auto_tile" if auto_tile else ""
    return f"{arch}_{model}{scope}_{mode}{tile}.json"


def _cycle_svg(cycles, requests, backbone, auto_tile):
    # One labeled bar per model per architecture. A log scale keeps the small
    # TSP budgets visible alongside HBM results several orders of magnitude larger.
    low = max(0, floor(log10(min(cycles.values()))) - 1)
    high = max(low + 1, ceil(log10(max(cycles.values()))))
    top, bottom = 165, 489

    def y(exponent):
        return bottom - (exponent - low) * (bottom - top) / (high - low)

    title = ("主体层" if backbone else "整模") + " Decode 计算周期"
    if auto_tile:
        title += " · 自动分块"
    request = requests["llama3_70b"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="552" viewBox="0 0 1160 552" role="img">',
        f'<title>{title}</title>',
        '<rect width="1160" height="552" fill="white"/>',
        '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#182e40">',
        f'<text x="42" y="49" font-size="29" font-weight="600">{title}</text>',
        f'<text x="43" y="82" font-size="16">Batch {request["batch"]} · {request["decode_steps"]} 步 Decode · 跨片传输耗时按零计</text>',
        '<text x="43" y="130" font-size="15">关键路径周期（对数刻度）</text>',
    ]
    for index, (model, (name, color)) in enumerate(MODELS.items()):
        x = 604 + 261 * index
        history = requests[model]["sequence_length"]
        svg.extend([f'<rect x="{x}" y="62" width="16" height="16" rx="2" fill="{color}"/>',
                    f'<text x="{x+23}" y="76" font-size="16" font-weight="600">{name}</text>',
                    f'<text x="{x+23}" y="100" font-size="14" fill="#485d70">历史 token {history:,}</text>'])
    for exponent in range(low, high + 1):
        row = y(exponent)
        svg.extend([f'<line x1="86" x2="1130" y1="{row:.2f}" y2="{row:.2f}" stroke="#dbe3ea"/>',
                    f'<text x="76" y="{row+5:.2f}" text-anchor="end" font-size="14">10'
                    f'<tspan dy="-6" font-size="10">{exponent}</tspan></text>'])
    for group, (arch, label) in enumerate(ARCHITECTURES.items()):
        center = 166 + 168 * group
        svg.append(f'<text x="{center}" y="524" text-anchor="middle" font-size="16" font-weight="600">{label}</text>')
        for index, (model, (name, color)) in enumerate(MODELS.items()):
            value = cycles[arch, model]
            x = center - 34 + 68 * index
            row = y(log10(value))
            svg.extend([f'<rect class="bar" x="{x-26}" y="{row:.2f}" width="52" height="{bottom-row:.2f}" fill="{color}">'
                        f'<title>{label} · {name} · {value:,} cycles</title></rect>',
                        f'<text x="{x}" y="{row-9:.2f}" text-anchor="middle" font-size="12">{value:,}</text>'])
    svg.append('</g></svg>')
    return "\n".join(svg) + "\n"


def refresh_cycle_chart(folder, *, backbone=False, auto_tile=False):
    """Publish a chart only when all eight named reports describe comparable requests."""
    scope = "backbone" if backbone else "full"
    cycles, requests, workloads = {}, {}, {}
    for arch in ARCHITECTURES:
        settings = None
        for model in MODELS:
            path = folder / report_filename(arch, model, "timing", backbone, auto_tile)
            try:
                report = json.loads(path.read_bytes())
                request = report["request"]
                value = report["critical_path_cycles"]
                configuration = report["configuration"]
                hardware = (configuration["hardware"], configuration["execution"])
                bounds = (report["stages"][0]["layers"][0], report["stages"][-1]["layers"][1])
                workload = (request, bounds, configuration["routing"])
                if (report["architecture"] != arch or report["model"] != model or report["mode"] != "timing"
                        or report["model_scope"] != scope or ("tile_search" in report) != auto_tile
                        or type(value) is not int or value <= 0
                        or any(type(request[k]) is not int or request[k] <= 0
                               for k in ("sequence_length", "batch", "decode_steps"))
                        or (settings is not None and settings != hardware)
                        or workloads.setdefault(model, workload) != workload):
                    return None
                cycles[arch, model], requests[model], settings = value, request, hardware
            except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
                return None
    if len({(r["batch"], r["decode_steps"]) for r in requests.values()}) != 1:
        return None
    path = folder / f"model_cycles_{scope}{'_auto_tile' if auto_tile else ''}.svg"
    svg = _cycle_svg(cycles, requests, backbone, auto_tile)
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch) / path.name
        tmp.write_text(svg, encoding="utf-8")
        tmp.replace(path)
    return path
