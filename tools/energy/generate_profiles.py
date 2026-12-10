"""Rebuild 12 nm runtime coefficients from the retained estimator conversions."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURES = ("ascend", "tpu", "tsp", "cim_tsp")


def key(row):
    return row["component"], row["action"], tuple(sorted(row["attributes"].items())), row["unit"]


def generate(output):
    table = json.loads(Path(__file__).with_name("target-conversions.json").read_bytes())
    sources = json.loads(Path(__file__).with_name("source-estimates.json").read_bytes())
    values = {arch: {} for arch in ARCHITECTURES}
    for row in table["rows"]:
        filename, pointer = row["source_ref"].split("#/")
        if filename != "source-estimates.json":
            raise ValueError(f"Unknown estimator export {filename}")
        evidence = sources
        for field in pointer.split("/"):
            evidence = evidence[field]
        if evidence is None:
            raise ValueError(f"Missing source estimate for {pointer}")
        rule = row.get("scaling_rule")
        if rule is None and row.get("target_evidence") != "source_operating_point":
            raise ValueError(f"No target conversion for {key(row)}")
        factor = table["scaling_rules"][rule]["scaling_factor"] if rule else 1
        value = row["source_value"] * factor
        by_action = values[row["architecture"]]
        if key(row) in by_action or value != row["target_value"]:
            raise ValueError(f"Duplicate or inconsistent reference conversion for {key(row)}")
        by_action[key(row)] = value

    profiles = {}
    for arch, by_action in values.items():
        profile = json.loads((ROOT / "configs/energy/profiles" / f"{arch}.json").read_bytes())
        if profile["operating_point"] != table["operating_point"]:
            raise ValueError("Operating point differs from the reference conversion")
        for row in profile["coefficients"]:
            row["value"] = by_action.pop(key(row))
        if by_action:
            raise ValueError(f"Unmatched conversions for {arch}")
        profiles[arch] = profile
    output.mkdir(parents=True, exist_ok=True)
    for arch, profile in profiles.items():
        (output / f"{arch}.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Rebuilt {len(table['rows'])} coefficients across {len(profiles)} profiles in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/energy/profiles")
    generate(parser.parse_args().output_dir)
