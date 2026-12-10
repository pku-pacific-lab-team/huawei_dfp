"""Run one Decode workload and optionally replay its physical interconnect."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.simulators import SIMULATORS
from src.runtime.backends import BACKENDS
from src.runtime.summary import output_file, publish_summary, write_json
from src.system.energy import LinkTraffic, summarize_system_energy
from src.system.placement import high_compute_stages, place, replay_capacity
from src.system.replay import Replay
from src.system.report import communication_counts
from src.system.topology import CONFIG_DIR, load_config


def run(args):
    model, arch = args.model, args.arch
    request = DecodeRequest.for_model(model, args.batch, args.length, args.steps)
    backbone = args.scope == "backbone"
    stages = high_compute_stages(model, arch, backbone=backbone, hbm_chips=args.ascend_tpu_chips)
    report = SIMULATORS[model](request, arch, load_hardware(arch), stages=stages,
                               backbone=backbone, auto_tile=True)
    folder = args.output_dir or ROOT / "results" / args.level / arch / model / args.scope
    folder.mkdir(parents=True, exist_ok=True)
    energy = report["energy"]
    ops = 2 * sum(step["logical_useful_macs"] for step in report["step_totals"])
    summary = dict(architecture=arch, model=model, scope=args.scope, level=args.level,
                   **asdict(request), active_chips=len(report["chips"]), useful_ops=ops,
                   compute_cycles=report["critical_path_cycles"],
                   chip_dynamic_j=energy["modeled_dynamic_energy_pj"] * 1e-12,
                   energy_status=energy["status"])
    power = energy["average_modeled_dynamic_power"]
    if power:
        summary["compute_us"] = power["elapsed_seconds"] * 1e6
    if args.level == "system":
        config = load_config(arch, args.network_dir)
        fabric, slots, placement = place(report, config)
        events = report["communication_events"]
        traffic = LinkTraffic(fabric, slots)
        trace = output_file(folder / "actions.jsonl") if args.trace else nullcontext()
        with trace as stream:
            def record(action):
                traffic.record(action)
                if stream is not None:
                    stream.write(json.dumps(action, allow_nan=False) + "\n")
            replay = Replay(report, events, fabric, slots).run(record, breakdown=True)
        capacity = replay_capacity(report, slots, fabric, events, replay)
        counts = communication_counts(replay, fabric.family == "tsp")
        elapsed = replay["system_ns"]
        energy = summarize_system_energy(report, counts, traffic, capacity["level"], elapsed)
        summary.update(dynamic_j=energy["modeled_energy_joules"], energy_status=energy["status"],
                       communication_dynamic_j=energy["communication"]["modeled_energy_joules"],
                       endpoint_tx_bytes=counts["endpoint_read_bytes"],
                       peak_memory_utilization=capacity["peak_utilization"])
        if elapsed is not None:
            summary.update(system_us=elapsed / 1000, system_us_per_step=elapsed / (1000 * request.decode_steps))
            summary.update({key + "_us": ns / 1000 for key, ns in replay["critical_path_ns"].items()})
        else:
            summary["timing_status"] = ", ".join(replay["missing_parameters"])
        if args.detail:
            write_json(folder / "network.json", dict(replay=replay, capacity=capacity, placement=placement, energy=energy))
    else:
        summary["dynamic_j"] = summary["chip_dynamic_j"]
        summary.update({k + "_dynamic_j": v["modeled_dynamic_energy_pj"] * 1e-12
                        for k, v in report["by_operator"].items()})
    if summary["dynamic_j"]:
        summary["effective_tops_per_w"] = ops * 1e-12 / summary["dynamic_j"]
    if args.detail:
        write_json(folder / "model.json", report)
    publish_summary(folder, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIMULATORS)
    parser.add_argument("arch", choices=BACKENDS)
    parser.add_argument("--level", choices=("model", "system"), default="system")
    parser.add_argument("--scope", choices=("full", "backbone"), default="backbone")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=None, help="Initial KV length")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--ascend-tpu-chips", type=int, choices=(8, 64), default=64)
    parser.add_argument("--network-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Write physical system replay actions to JSONL")
    args = parser.parse_args(argv)
    if args.trace and args.level != "system":
        parser.error("--trace requires --level system")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Simulation failed: {exc}\n")


if __name__ == "__main__":
    main()
