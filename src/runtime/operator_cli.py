"""Run an individual operator and publish its execution and energy summary."""
import argparse
from pathlib import Path

from ..models.chip import load_hardware
from ..models.energy import operator_energy
from ..operators.primitives import Gemm
from ..utils.workload import load_workload_config, parse_workloads
from .simulation import simulate_gemm
from .summary import publish_summary, write_json
from .workloads import execute_workload

ROOT = Path(__file__).resolve().parents[2]


def main(architecture, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", default="tiny_gemm.json")
    parser.add_argument("--mode", choices=("timing", "count"), default="timing")
    parser.add_argument("--detail", action="store_true", help="Include the native operator and action ledger")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        config = load_workload_config(args.workload, ROOT / "configs")
        spec = load_hardware(architecture)
        options = dict(mode=args.mode, include_details=True)
        if "gemm" in config:
            work, = parse_workloads(config)
            if work.data_format != "INT8":
                raise ValueError("GEMM requires INT8 inputs")
            result = simulate_gemm(Gemm(*work.shape), architecture, spec, **options)
        else:
            result = execute_workload(config, architecture, lambda: spec, **options)
        data = result.to_dict()
        actions = data["action_counts"]
        energy, missing = operator_energy(architecture, actions)
        name = config.get("operation", "gemm")
        summary = dict(architecture=architecture, operator=name, mode=args.mode, active_chips=1,
                       dynamic_energy_pj=energy, energy_status="partial" if missing else "available")
        if result.cycle_count is not None:
            summary["cycles"] = result.cycle_count
            timing = result.native_report["timing"]
            stages = timing.get("elapsed_cycles", {}).get("by_stage") or {}
            summary.update({stage + "_cycles": count for stage, count in stages.items()})
            if not stages and result.arithmetic_cycles:
                summary["arithmetic_cycles"] = result.arithmetic_cycles
                summary["control_cycles"] = result.control_cycles
        if result.latency_s is not None:
            summary["latency_us"] = result.latency_s * 1e6
        logical = data["work_counts"]["logical"]
        ops = logical.get("operations")
        if ops is not None:
            summary["useful_ops"] = ops
            if energy:
                summary["effective_tops_per_w"] = ops / energy
        directory = args.output_dir or ROOT / "results" / "operators" / architecture / Path(args.workload).stem
        publish_summary(directory, summary)
        if args.detail:
            write_json(directory / "operator.json", dict(result=data, detail=result.to_detailed_dict(),
                                                         unavailable_energy_actions=missing))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{architecture}: {exc}\n")
