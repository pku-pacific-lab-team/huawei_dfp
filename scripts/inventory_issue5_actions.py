"""Inventory modeled Decode actions without assigning energy coefficients."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.energy import profile_bindings
from src.operators.energy_mapping import ACTION_FIELDS, action_selector


ARCHITECTURES = ("ascend", "tpu", "tsp", "tsp_cim")
MODELS = ("llama3_70b", "deepseek_r1")
OPERATORS = ("gemm", *sorted(p.stem for p in (ROOT / "configs/workload/operators").glob("*.json")))
VARIANTS = {
    "ascend": ("cross_k", ()),
    "tpu": ("cmem_bypass", ("--cmem-mode", "bypass", "--schedule", "serial")),
    "tsp": ("cross_k", ()),
    "tsp_cim": ("cross_k_serialized", ("--load-overlap", "serialized")),
}


def read_report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cases(out):
    fixture = out / "variants/cross_k_workload.json"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps({"operation": "gemm", "gemm": {"M": 4, "K": 640, "N": 640},
                                   "data_format": "INT8"}) + "\n", encoding="utf-8")
    for arch in ARCHITECTURES:
        for model in MODELS:
            for folder, mode in (("full", "count"), ("timing", "timing")):
                options = ("--model", model, "--mode", mode)
                # Compare action counts at the same fixed tiling in the two modes.
                if mode == "timing":
                    options += ("--no-auto-tile",)
                yield arch, out / folder / f"{arch}_{model}.json", options
        for operator in OPERATORS:
            workload = "tiny_gemm.json" if operator == "gemm" else f"operators/{operator}.json"
            yield arch, out / "operators" / f"{arch}_{operator}.json", (
                "--workload", workload, "--report-format", "operator", "--mode", "count")
        variant, options = VARIANTS[arch]
        yield arch, out / "variants" / f"{arch}_{variant}.json", (
            "--workload", str(fixture), "--report-format", "operator", "--mode", "timing", *options)


def profile_references(report):
    frequencies = Counter()
    macs = Counter()
    for chip in report["chips"]:
        for index, step in enumerate(chip["steps"]):
            bindings = profile_bindings(chip, step)
            frequencies.update(bindings)
            macs[index] += sum(report["profiles"][ref]["useful_macs"] * count for ref, count in bindings.items())
    for index, totals in enumerate(report["step_totals"]):
        if macs[index] != totals["executed_useful_macs"]:
            raise ValueError(f"Mismatched expanded MACs: {report['architecture']}/{report['model']} step {index}")
    return frequencies


def load_case(out, arch, relative, mode):
    report = read_report(out / relative)
    if report["architecture"] != arch or report["mode"] != mode:
        raise ValueError(f"Wrong architecture or mode in {relative}")
    return report


def observe(rows, arch, actions, example, multiplicity=1):
    for action_id, action in actions.items():
        selector = action_selector(arch, action_id, action)
        semantic = tuple(sorted(selector["attributes"].items()))
        key = (arch, selector["native_action"], *(selector[field] for field in ACTION_FIELDS), semantic)
        entry = rows.setdefault(key, {"scopes": set(), "count_statuses": set(), "examples": {}, "full_totals": {}})
        entry["scopes"].add(action["scope"])
        entry["count_statuses"].add(action["status"])
        case, pointer = example
        count = action["count"]
        family = case.partition("/")[0]
        previous = entry["examples"].get(family)
        if previous is None or (not previous["count"] and count):
            token = action_id.replace("~", "~0").replace("/", "~1")
            entry["examples"][family] = {"report": case, "pointer": f"{pointer}/{token}", "count": count}
        if family == "full":
            totals = entry["full_totals"]
            total = totals.get(case, 0)
            totals[case] = None if count is None or total is None else total + count * multiplicity


def build_inventory(out):
    rows, coverage = {}, {}
    for arch in ARCHITECTURES:
        for model in MODELS:
            name = f"{arch}_{model}.json"
            relative = f"full/{name}"
            report = load_case(out, arch, relative, "count")
            timed = load_case(out, arch, f"timing/{name}", "timing")
            if any(run["model"] != model or run["model_scope"] != "full" for run in (report, timed)) or any(
                report[field] != timed[field] for field in ("request", "stages", "configuration")
            ):
                raise ValueError(f"Count/timing workloads disagree in {name}")
            references = profile_references(report)
            timing_references = profile_references(timed)
            if references != timing_references:
                raise ValueError(f"Count/timing profile references disagree in {name}")
            for ref, multiplicity in sorted(references.items()):
                nodes = report["profiles"][ref]["nodes"]
                timed_nodes = timed["profiles"][ref]["nodes"]
                if [(n["id"], n["action_counts"]) for n in nodes] != [
                    (n["id"], n["action_counts"]) for n in timed_nodes
                ]:
                    raise ValueError(f"Count/timing actions disagree in {name}/{ref}")
                for index, node in enumerate(nodes):
                    observe(rows, arch, node["action_counts"], (relative, f"#/profiles/{ref}/nodes/{index}/action_counts"),
                            multiplicity)
            communication = read_report(out / "full" / f"{arch}_{model}.communication.json")
            coverage[name] = {"chips": len(report["chips"]), "request": report["request"],
                              "profile_invocations": sum(references.values()),
                              "logical_communication_events": dict(sorted(Counter(e["kind"] for e in communication["events"]).items())),
                              "zero_network_compute_path_cycles": timed["critical_path_cycles"]}
        for operator in OPERATORS:
            relative = f"operators/{arch}_{operator}.json"
            report = load_case(out, arch, relative, "count")
            observe(rows, arch, report["action_counts"], (relative, "#/action_counts"))
        variant = VARIANTS[arch][0]
        relative = f"variants/{arch}_{variant}.json"
        report = load_case(out, arch, relative, "timing")
        observe(rows, arch, report["action_counts"], (relative, "#/action_counts"))

    inventory = []
    for (arch, native_id, *values, semantic), entry in sorted(rows.items()):
        inventory.append({"architecture": arch, "native_action": native_id, **dict(zip(ACTION_FIELDS, values, strict=True)),
                          "attributes": dict(semantic), **entry, "scopes": sorted(entry["scopes"]),
                          "count_statuses": sorted(entry["count_statuses"])})
    return {"schema_version": 1, "coverage": coverage, "actions": inventory}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-reports", action="store_true", help="Only rebuild the inventory from existing reports")
    args = parser.parse_args(argv)
    out = ROOT / "results/issue5/action-inventory"
    if not args.reuse_reports:
        for arch, path, options in cases(out):
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / f"{arch}.py"), *options,
                                     "--output", str(path)], cwd=ROOT, stdout=subprocess.DEVNULL, timeout=180)
            if result.returncode:
                raise SystemExit(f"Could not generate {path}")

    inventory = build_inventory(out)
    report = out / "action_inventory.json"
    report.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    by_arch = defaultdict(Counter)
    for action in inventory["actions"]:
        by_arch[action["architecture"]][action["role"]] += 1
    for arch in ARCHITECTURES:
        print(f"{arch}: {dict(by_arch[arch])}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
