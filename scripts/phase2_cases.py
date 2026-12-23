"""Collect the report's fixed-placement Decode cases, including paired R1 routes."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.simulators import SIMULATORS
from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import reuse_route_profiles
from src.system.placement import high_compute_stages, place, replay_capacity
from src.system.replay import Replay
from src.system.spread import scenario_design, scenario_routing
from src.system.topology import load_config

DATA = ROOT / "results" / "phase2" / "cases"
KV_LENGTHS = {
    "llama3_70b": (512, 1024, 2048, 4096),
    "deepseek_r1": (2048, 8192, 32768, 131072),
}
BATCHES = (1, 2, 4, 8)


def case_directory(arch, hbm_chips):
    if arch in ("ascend", "tpu", "h100", "a100") and hbm_chips == 8:
        return DATA.parent / "cases-8chip"
    return DATA


def run_case(model, arch, batch, length, *, breakdown=False, hbm_chips=64):
    request = DecodeRequest.for_model(model, batch, length, 2)
    hardware = load_hardware(arch)
    config = load_config(arch)
    sim = SIMULATORS[model]
    stages = high_compute_stages(model, arch, backbone=True, hbm_chips=hbm_chips)
    options = dict(backbone=True, auto_tile=True, stages=stages)
    profile = "high_compute_8" if arch in ("ascend", "tpu", "h100", "a100") and hbm_chips == 8 else "high_compute"
    case = dict(model=model, architecture=arch, request=asdict(request), auto_tile=True,
                placement_profile=profile, breakdown=breakdown)
    try:
        with reuse_route_profiles():
            report = sim(request, arch, hardware, **options)
            if model == "llama3_70b" and arch == "cim_tsp":
                case["cross_step_gate_pinning"] = any(
                    node.get("weight_residency", {}).get("pinned_per_domain", 0) > 0
                    for profile in report["profiles"].values() for node in profile["nodes"]
                    if node["id"] == "ffn.gate"
                )
            fabric, slots, placement = place(report, config)
            case.update(active_chips=placement["active_chips"], mapping_hash=placement["mapping_hash"])
            scenarios = scenario_design(report, config, slots) if model == "deepseek_r1" else [None]
            samples = []
            for sample in scenarios:
                record = {}
                if sample is not None:
                    routing = scenario_routing(sample["trace"])
                    overrides = routing["overrides"]
                    report = sim(request, arch, hardware, **options, routing=routing)
                    assert all(report["routing"][f"step.{r['step']}/layer.{r['layer']}"]["assignments"] ==
                               r["assignments"] for r in overrides)
                    record.update(scenario=sample["scenario"], seed=sample["seed"],
                                  trace_sha256=hashlib.sha256(json.dumps(overrides).encode()).hexdigest())
                events = report["communication_events"]
                replay = Replay(report, events, fabric, slots)
                run = replay.run(lambda _: None, breakdown=breakdown)
                del replay
                cap = replay_capacity(report, slots, fabric, events, run)
                if run["system_ns"] is None:
                    raise ValueError(run["missing_parameters"])
                record.update(ms_per_step=run["system_ns"]/request.decode_steps/1e6,
                              peak_memory=cap["peak_utilization"])
                if breakdown:
                    record["breakdown_ms"] = {k: ns/request.decode_steps/1e6
                                              for k, ns in run["critical_path_ns"].items()}
                    assert math.isclose(sum(record["breakdown_ms"].values()), record["ms_per_step"])
                samples.append(record)
            case.update(status="ok", ms_per_step=fmean(s["ms_per_step"] for s in samples), samples=samples)
    except BlockCapacityError as exc:
        case.update(status="capacity_exceeded", capacity=exc.to_dict())
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("ascend", "tpu", "h100", "a100", "tsp", "cim_tsp"))
    parser.add_argument("model", choices=tuple(SIMULATORS))
    parser.add_argument("--batch", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--length", type=int, nargs="+", help="Initial KV lengths (defaults to the model's scan grid)")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--ascend-tpu-chips", type=int, choices=(8, 64), default=64)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    directory = args.output_dir or case_directory(args.arch, args.ascend_tpu_chips)
    directory.mkdir(parents=True, exist_ok=True)
    for b in args.batch:
        for length in args.length or KV_LENGTHS[args.model]:
            suffix = "_breakdown" if args.breakdown else ""
            path = directory / f"{args.arch}_{args.model}_{b}_{length}{suffix}.json"
            case = run_case(args.model, args.arch, b, length, breakdown=args.breakdown, hbm_chips=args.ascend_tpu_chips)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(case, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(path)
            print(path.stem, case["status"], case.get("ms_per_step"), flush=True)
