"""Grouped Decode cycle charts from the four architectures' timing reports."""
import json
from math import ceil, floor, log10
from pathlib import Path
from tempfile import TemporaryDirectory


ARCHITECTURES = {"ascend": "Ascend", "tpu": "TPU", "tsp": "TSP", "tsp_cim": "TSP-CIM"}
MODELS = {"llama3_70b": ("LLaMA3-70B", "#2465a8"), "deepseek_r1": ("DeepSeek-R1", "#c45c21")}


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
        center = 216 + 260 * group
        svg.append(f'<text x="{center}" y="524" text-anchor="middle" font-size="18" font-weight="600">{label}</text>')
        for index, (model, (name, color)) in enumerate(MODELS.items()):
            value = cycles[arch, model]
            x = center - 56 + 112 * index
            row = y(log10(value))
            svg.extend([f'<rect class="bar" x="{x-38}" y="{row:.2f}" width="76" height="{bottom-row:.2f}" fill="{color}">'
                        f'<title>{label} · {name} · {value:,} cycles</title></rect>',
                        f'<text x="{x}" y="{row-9:.2f}" text-anchor="middle" font-size="14">{value:,}</text>'])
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
