"""Check the coefficient mapping against the generated Issue #5 action inventory."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.operators.energy_mapping import SELECTORS, coefficient_target, match_action


RESULTS = ROOT / "results/issue5/action-inventory"
MAPPING = ROOT / "configs/energy/action_mapping.json"


def check_mapping(inventory, mapping):
    if inventory["schema_version"] != 1 or mapping["schema_version"] != 1:
        raise ValueError("Unsupported action inventory or mapping schema")
    if mapping["operating_point"] != {"process_nm": 12, "clock_hz": 1_000_000_000}:
        raise ValueError("Expected the fixed energy operating point")
    rows, required, matched = [], {}, set()
    rules = mapping["rules"]
    if not inventory["actions"]:
        raise ValueError("Action inventory is empty")
    for rule in rules:
        if not rule["match"] or set(rule["match"]) - SELECTORS:
            raise ValueError(f"Invalid action selector: {rule['match']}")
        disposition = rule.get("disposition", "mapped")
        if disposition == "mapped":
            if ("target" not in rule or rule.get("boundary") not in mapping["boundaries"]
                    or set(rule["target"]) - {"action", "component", "count_unit", "attributes", "route_from"}):
                raise ValueError(f"Invalid coefficient mapping: {rule}")
        elif disposition not in {"diagnostic", "unavailable"} or "target" in rule or not rule.get("reason"):
            raise ValueError(f"Invalid non-billable mapping: {rule}")
        if "boundary" in rule and rule["boundary"] not in mapping["boundaries"]:
            raise ValueError(f"Unknown accounting boundary: {rule['boundary']}")

    for source in inventory["actions"]:
        rule = match_action(source, rules)
        matched.add(rules.index(rule))
        disposition = rule.get("disposition", "mapped")
        row = dict(source, disposition=disposition)
        if "boundary" in rule:
            row["boundary"] = rule["boundary"]
        if disposition == "mapped":
            if source["role"] != "action":
                raise ValueError("Reference and summary rows cannot map to coefficients")
            key, unit, factor = coefficient_target(source, rule["target"])
            row.update(coefficient_key=key, count_unit=unit, count_multiplier=factor,
                       coefficient_status="unavailable")
            lookup = json.dumps(key, sort_keys=True)
            entry = required.setdefault(lookup, {**key, "unit": f"pJ/{unit}", "boundary": rule["boundary"],
                                                 "value": None, "status": "unavailable", "input_bases": set()})
            if (entry["unit"], entry["boundary"]) != (f"pJ/{unit}", rule["boundary"]):
                raise ValueError(f"Conflicting coefficient requirements for {key}")
            entry["input_bases"].add(source["basis"])
        else:
            row["reason"] = rule["reason"]
        rows.append(row)
    if len(matched) != len(rules):
        raise ValueError(f"Rules not exercised by this inventory: {sorted(set(range(len(rules))) - matched)}")

    coefficients = [dict(entry, input_bases=sorted(entry["input_bases"]))
                    for _, entry in sorted(required.items())]
    return {"schema_version": 1, "operating_point": mapping["operating_point"],
            "accounting_policy": mapping["accounting_policy"], "coverage_gaps": mapping["coverage_gaps"],
            "dispositions": dict(Counter(row["disposition"] for row in rows)),
            "coefficient_requirements": coefficients, "actions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=RESULTS / "action_inventory.json")
    args = parser.parse_args()
    report = check_mapping(json.loads(args.inventory.read_text(encoding="utf-8")),
                           json.loads(MAPPING.read_text(encoding="utf-8")))
    out = RESULTS / "energy_mapping_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(report['actions'])} inventory rows: {report['dispositions']}")
    print(f"{len(report['coefficient_requirements'])} distinct coefficient keys; no values assigned")
    print(out)


if __name__ == "__main__":
    main()
