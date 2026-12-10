"""Refresh Phase 2 Macro AE from the hardware profile and already completed workloads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.chip import load_hardware

REPORTS = ROOT / "deliverables/phase2"
MACRO_CONFIG = "configs/hardware/cim_macro.json"
DELIVERY = REPORTS / "CIM-TSP存算架构系统性评估报告.md"
START = "<!-- macro-ae:start -->"
END = "<!-- macro-ae:end -->"
SCOPES = ("CIM Cluster（单核）", "CIM-TSP（16 核 Die）")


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


def cell(ae):
    return f"{ae['tops_per_mm2']:.1f}（Macro 折算）"


def notes(ae):
    r = ae["reference"]
    a, w = ae["target_activation_bits"], ae["target_weight_bits"]
    precision = f"INT{a}" if a == w else f"INT{a} × INT{w}"
    description = (
        f"本阶段按 Macro 层级评估 AE。{r['process_nm']} nm 文献实测值为 {r['tops_per_mm2']:g} TOPS/mm²"
        f"（{r['activation_bits']} 位输入、{r['weight_bits']} 位权重）。按位宽乘积折算，{precision} 在 "
        f"{r['clock_hz']/1e6:g} MHz 下为 {ae['at_reference_clock_tops_per_mm2']:.1f} TOPS/mm²。"
        f"假设面积和每周期吞吐不变，外推至 {ae['target_clock_hz']/1e9:g} GHz 为 {ae['tops_per_mm2']:.1f} TOPS/mm²。"
    )
    boundary = (
        "单核 AE 目标为 > 2 TOPS/mm²。两行均按 Macro 口径折算。汇总 16 核时，阵列峰值算力和 Macro "
        f"面积均增加至 16 倍，面效仍为 {ae['tops_per_mm2']:.1f} TOPS/mm²。完整芯片的物理面效还须计入共享存储、外围逻辑与互连面积。"
    )
    return description, boundary


def note_block(ae):
    description, boundary = notes(ae)
    ref = ae["reference"]
    links = f"[Lee 等（2022）]({ref['measurement_source']})　[对照表 I]({ref['normalization_source']})"
    return f"{START}\n{description} {links}\n\n{boundary}\n{END}"


def update_markdown(path, ae):
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines(keepends=True)
    for scope in SCOPES:
        index, = [i for i, line in enumerate(lines) if line.startswith(f"| {scope} |")]
        fields = lines[index].split("|")
        fields[5] = f" {cell(ae)} "
        lines[index] = "|".join(fields)
    text = "".join(lines)
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"Missing or ambiguous Macro AE section in {path}")
    updated = re.sub(f"{START}.*?{END}", lambda _: note_block(ae), text, flags=re.S)
    if updated != content:
        path.write_text(updated, encoding="utf-8")


def update_authored_reports(ae):
    update_markdown(REPORTS / "dfp-system-evaluation-integrated.md", ae)
    if DELIVERY.exists():
        update_markdown(DELIVERY, ae)


def update_word(path, ae):
    # Edit the published Word template in place, keeping its table styles and all exhibits.
    from docx import Document
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    doc = Document(path)
    table, = [t for t in doc.tables if [r.cells[0].text for r in t.rows[1:]] == list(SCOPES)]
    description, boundary = notes(ae)
    intro, = [p for p in doc.paragraphs if p.text.startswith("本阶段按 Macro 层级评估 AE。")]
    scope, = [p for p in doc.paragraphs if p.text.startswith("单核 AE 目标为")]
    changes = [(row.cells[4].paragraphs[0].runs[0], cell(ae)) for row in table.rows[1:]]
    changes.extend([(intro.runs[0], description), (scope.runs[0], boundary)])
    dirty = False
    for run, value in changes:
        if run.text != value:
            run.text = value
            dirty = True
    links = intro._p.xpath("w:hyperlink")
    for link, field in zip(links, ("measurement_source", "normalization_source"), strict=True):
        rid = qn("r:id")
        url = ae["reference"][field]
        if doc.part.rels[link.get(rid)].target_ref != url:
            link.set(rid, doc.part.relate_to(url, RT.HYPERLINK, is_external=True))
            dirty = True
    if dirty:
        doc.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", type=Path, help="also refresh table 6-1 in the existing Word delivery (python-docx)")
    args = parser.parse_args()
    hw = load_hardware("cim_tsp")
    execution_hash = macro_execution_hash()
    config_hash = sha256((ROOT / MACRO_CONFIG).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    variants = []
    for variant in ("", "-8chip"):
        folder = REPORTS / ("figures" + variant)
        path = folder / "figure-data.json"
        data = json.loads(path.read_bytes())
        if data.get("macro_execution_sha256") != execution_hash:
            raise ValueError(f"{path}: Macro execution profile changed; regenerate workload data and report")
        ae = report_estimate(hw, data["conditions"])
        if [row[0] for row in data["sow"]] != list(SCOPES):
            raise ValueError(f"{path}: unexpected SOW rows")
        for row in data["sow"]:
            row[4] = cell(ae)
        data["sow_macro_ae"] = ae
        data["conditions"]["config_sha256_lf"][MACRO_CONFIG] = config_hash
        variants.append((variant, folder, path, data, ae))

    if args.docx:
        update_word(args.docx, ae)
    update_authored_reports(ae)
    for variant, folder, path, data, ae in variants:
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if payload != path.read_text(encoding="utf-8"):
            path.write_text(payload, encoding="utf-8")
        update_markdown(folder / "README.md", ae)
        update_markdown(REPORTS / f"dfp-system-evaluation{variant}.md", ae)
    print(f"Phase 2 Macro AE: {cell(ae)} TOPS/mm²")


if __name__ == "__main__":
    main()
