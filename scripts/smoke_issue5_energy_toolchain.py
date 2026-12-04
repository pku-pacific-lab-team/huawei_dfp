"""Build the pinned estimators and verify a small ERT against their source data."""

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "validation/issue5/toolchain-smoke.yaml"
TOOLS = ("accelergy", "accelergy-aladdin-plug-in", "accelergy-cacti-plug-in", "cacti")


def git_args(directory):
    # WSL Git cannot resolve a gitdir stored as an absolute Windows drive path.
    pointer = (ROOT / ".git").resolve()
    if pointer.is_file() and re.match(r"gitdir: [A-Za-z]:[/\\]", pointer.read_text()):
        windows_path = subprocess.check_output(
            ["wslpath", "-w", directory], text=True
        ).strip()
        return ["git.exe", "-C", windows_path]
    return ["git", "-C", directory]


def export_tools(work):
    listing = subprocess.check_output(
        [*git_args(ROOT), "ls-files", "--stage", "--", "third_party"], text=True
    )
    pins = {}
    for line in listing.splitlines():
        metadata, path = line.split("\t", 1)
        mode, revision, stage = metadata.split()
        if mode == "160000" and stage == "0":
            pins[path] = revision

    revisions = {}
    archive = work / "source.tar"
    for name in TOOLS:
        path = f"third_party/{name}"
        if path not in pins:
            raise RuntimeError(f"Missing gitlink for {path}.")
        revisions[name] = pins[path]
        destination = work / name
        destination.mkdir()
        with archive.open("wb") as stream:
            subprocess.run(
                [*git_args(ROOT / path), "archive", revisions[name]],
                stdout=stream,
                check=True,
            )
        subprocess.run(["tar", "-xf", archive, "-C", destination], check=True)
    return revisions


def run_logged(command, log, *, cwd, env=None):
    with log.open("w") as stream:
        result = subprocess.run(
            command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited with {result.returncode}. See {log}")


def query_cacti(work, output, attributes):
    width = attributes["width"]
    config = work / f"{output.name}.cfg"
    defaults = work / "accelergy-cacti-plug-in/default_cfg.cfg"
    settings = (
        f'-size (bytes) {attributes["depth"] * width // 8}',
        f'-read-write port {attributes["n_rw_ports"]}',
        f"-block size (bytes) {width // 8}",
        f'-technology (u) {attributes["technology"] / 1000}',
        f"-output/input bus width {width}",
        f'-UCA bank {attributes["n_banks"]}',
        '-cache type "ram"',
        "-tag size (b) 0",
        "-associativity 1",
    )
    config.write_text(defaults.read_text() + "\n" + "\n".join(settings) + "\n")
    run_logged(
        ["./cacti", "-infile", config],
        output / "cacti-sram.log",
        cwd=work / "cacti",
    )
    raw = config.with_suffix(".cfg.out")
    shutil.copyfile(config, output / "sram.cfg")
    shutil.copyfile(raw, output / "sram.cfg.out")
    with raw.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    return {key.strip(): value for key, value in row.items()}


def aladdin_table_row(work, table, latency_ns):
    source = work / "accelergy-aladdin-plug-in/data" / table
    with source.open(newline="") as stream:
        (row,) = (
            candidate for candidate in csv.DictReader(stream)
            if float(candidate["latency(ns)"]) == latency_ns
        )
    return row


def check_ert(work, output, arch, cacti_rows):
    tables = yaml.safe_load((output / "ERT.yaml").read_text())["ERT"]["tables"]
    summary = yaml.safe_load((output / "ERT_summary.yaml").read_text())
    energies = {
        (table["name"], action["name"]): action["energy"]
        for table in tables
        for action in table["actions"]
    }
    estimators = {
        entry["name"]: entry["estimator"]
        for table in summary["ERT_summary"]["table_summary"]
        for entry in table["primitive_estimation(s)"]
    }
    latency_ns = arch["attributes"]["global_cycle_seconds"] * 1e9
    records = []
    aladdin_tables = {
        "intmultiplier": ("multiplier.csv", 32, 2),
        "intadder": ("adder.csv", 32, 1),
        "reg": ("reg.csv", 1, 1),
        "fpadder": ("fp_sp_adder.csv", 32, 1),
        "fpmultiplier": ("fp_sp_multiplier.csv", 32, 2),
        "bitwise": ("bitwise.csv", 1, 1),
    }
    components = {item["name"]: item["attributes"] for item in arch["local"]}
    for item in arch["local"]:
        kind = item["class"]
        if kind == "SRAM":
            continue
        component = item["name"]
        attributes = components[component]
        table, base_width, exponent = aladdin_tables[kind]
        if kind in ("fpadder", "fpmultiplier"):
            width = attributes["exponent"] + attributes["mantissa"]
            if width != 32:
                raise ValueError(f"Expected an FP32 query for {component}")
        else:
            width = attributes["width"]
        row = aladdin_table_row(work, table, latency_ns)
        scale = (width / base_width) ** exponent
        records.append({
            "component": component,
            "action": "access",
            "estimator": "Aladdin_table",
            "query": components[component],
            "source_table": f"data/{table}",
            "table_latency_ns": latency_ns,
            "table_row": row,
            "width_scale": scale,
            "energy_pj_per_access": float(row["dynamic energy(pJ)"]) * scale,
        })
    for component, (source_table, row) in cacti_rows.items():
        for action in ("read", "write"):
            attributes = components[component]
            energy_nj = float(row[f"Dynamic {action} energy (nJ)"])
            energy_pj = energy_nj * 1000
            records.append({
                "component": component,
                "action": action,
                "estimator": "CactiSRAM",
                "query": attributes,
                "arguments": {"address_delta": 1, "data_delta": 1},
                "source_table": source_table,
                "random_cycle_ns": float(row["Random cycle time (ns)"]),
                "energy_nj_per_access": energy_nj,
                "energy_pj_per_access": energy_pj,
                "energy_pj_per_byte": energy_pj / (attributes["width"] / 8),
            })

    for record in records:
        component = f'{arch["name"]}.{record["component"]}'
        action = record["action"]
        energy = energies[component, action]
        expected = record["energy_pj_per_access"]
        estimator = estimators[component]
        if record["estimator"] != estimator:
            raise RuntimeError(f"{component} used {estimator}, expected {record['estimator']}.")
        if energy <= 0 or not math.isclose(energy, expected, rel_tol=1e-10):
            raise RuntimeError(f"{component}.{action} ERT has {energy} pJ, expected {expected} pJ.")
        record["ert_energy_pj_per_access"] = energy
    return records


def evaluate_fixture(fixture_path, output, *, include_shifter_table=False):
    output.mkdir(parents=True, exist_ok=True)
    arch = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))["architecture"]["subtree"][0]
    components = {item["name"]: item["attributes"] for item in arch["local"]}
    srams = [item["name"] for item in arch["local"] if item["class"] == "SRAM"]
    with tempfile.TemporaryDirectory(prefix="dfp-energy-") as temporary:
        work = Path(temporary)
        revisions = export_tools(work)
        run_logged(["make", "-j4", "opt"], output / "cacti-build.log", cwd=work / "cacti")
        # The upstream plug-in looks for ./cacti/cacti next to its wrapper.
        (work / "accelergy-cacti-plug-in/cacti").rmdir()
        (work / "accelergy-cacti-plug-in/cacti").symlink_to(work / "cacti")
        cacti_rows = {}
        for name in srams:
            query_dir = output / name if len(srams) > 1 else output
            query_dir.mkdir(exist_ok=True)
            row = query_cacti(work, query_dir, components[name])
            cacti_rows[name] = ((query_dir / "sram.cfg.out").relative_to(output).as_posix(), row)
        (work / "accelergy_config.yaml").write_text(yaml.safe_dump({
            "version": 0.4,
            # Load the classic Aladdin entry before the v0.4 Python plug-in.
            "estimator_plug_ins": [
                str(work / "accelergy-aladdin-plug-in/aladdin.estimator.yaml"),
                str(work / "accelergy-cacti-plug-in/cacti.estimator.yaml"),
            ],
            "primitive_components": [str(fixture_path)],
            "compound_components": [],
        }))
        run_logged(
            [
                sys.executable, "-c", "from accelergy.accelergy_console import main; main()",
                fixture_path, "-o", output, "-p", "12", "-f", "ERT", "ERT_summary",
            ],
            output / "accelergy.log",
            cwd=work,
            env={**os.environ, "PYTHONPATH": str(work / "accelergy")},
        )
        records = check_ert(work, output, arch, cacti_rows)
        if include_shifter_table:
            latency_ns = arch["attributes"]["global_cycle_seconds"] * 1e9
            row = aladdin_table_row(work, "shifter.csv", latency_ns)
            records.append({
                "component": "shifter",
                "action": "access",
                "estimator": "Aladdin CSV",
                "query": {"technology": arch["attributes"]["technology"], "width_proxy": 32},
                "source_table": "data/shifter.csv",
                "table_latency_ns": latency_ns,
                "table_row": row,
                "energy_pj_per_access": float(row["dynamic energy(pJ)"]),
                "assumption": "Use the table row directly as a 32-bit shift proxy. "
                              "The table does not specify the width.",
            })
    return {
        "tool_revisions": revisions,
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/issue5/toolchain-smoke")
    args = parser.parse_args()
    output = args.output.resolve()
    report = {"purpose": "toolchain_smoke", **evaluate_fixture(FIXTURE, output)}
    (output / "estimates.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(report['records'])} estimates against source data in {output}")


if __name__ == "__main__":
    main()
