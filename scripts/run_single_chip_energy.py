"""Run single-chip SwiGLU FFN energy comparison across the four architectures at 12nm / 1GHz."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.single_chip_energy import FFN_PRESETS, run_single_chip_ffn
from src.runtime.model_chart import ARCHITECTURES
from src.runtime.model_cli import add_auto_tile_argument
from src.utils.operator_report import write_report


CSV_FIELDS = (
    "workload",
    "architecture",
    "batch",
    "decode_steps",
    "active_chips",
    "auto_tile",
    "clock_hz",
    "elapsed_us_per_step",
    "tokens_per_second",
    "peak_memory_mib",
    "capacity_mib",
    "peak_memory_utilization",
    "logical_useful_ops",
    "dynamic_energy_mj_per_token",
    "onchip_leakage_mj_per_token",
    "total_energy_mj_per_token",
    "hbm_mj_per_token",
    "sram_mj_per_token",
    "mac_mj_per_token",
    "other_dynamic_mj_per_token",
    "average_dynamic_power_w",
    "onchip_leakage_power_w",
    "average_total_power_w",
    "effective_tops_per_w_dynamic",
    "effective_tops_per_w_total",
    "tokens_per_joule_dynamic",
    "tokens_per_joule_total",
    "energy_status",
)


def _csv_row(summary):
    breakdown = summary["dynamic_breakdown_mj_per_token"]
    hbm = breakdown.get("hbm", 0.0)
    sram = breakdown.get("sram", 0.0) + breakdown.get("ascend_route", 0.0)
    mac = breakdown.get("digital_mac", 0.0) + breakdown.get("cim_mac", 0.0)
    other = max(0.0, summary["dynamic_energy_mj_per_token"] - hbm - sram - mac)
    return {
        "workload": summary["workload"],
        "architecture": summary["architecture"],
        "batch": summary["batch"],
        "decode_steps": summary["decode_steps"],
        "active_chips": summary["active_chips"],
        "auto_tile": summary["auto_tile"],
        "clock_hz": summary["clock_hz"],
        "elapsed_us_per_step": summary["elapsed_us_per_step"],
        "tokens_per_second": summary["tokens_per_second"],
        "peak_memory_mib": summary["peak_memory_bytes"] / (1024 ** 2),
        "capacity_mib": summary["capacity_bytes"] / (1024 ** 2),
        "peak_memory_utilization": summary["peak_memory_utilization"],
        "logical_useful_ops": summary["logical_useful_ops"],
        "dynamic_energy_mj_per_token": summary["dynamic_energy_mj_per_token"],
        "onchip_leakage_mj_per_token": summary["onchip_leakage_mj_per_token"],
        "total_energy_mj_per_token": summary["total_energy_mj_per_token"],
        "hbm_mj_per_token": hbm,
        "sram_mj_per_token": sram,
        "mac_mj_per_token": mac,
        "other_dynamic_mj_per_token": other,
        "average_dynamic_power_w": summary["average_dynamic_power_w"],
        "onchip_leakage_power_w": summary["onchip_leakage_power_w"],
        "average_total_power_w": summary["average_total_power_w"],
        "effective_tops_per_w_dynamic": summary["effective_tops_per_w_dynamic"],
        "effective_tops_per_w_total": summary["effective_tops_per_w_total"],
        "tokens_per_joule_dynamic": summary["tokens_per_joule_dynamic"],
        "tokens_per_joule_total": summary["tokens_per_joule_total"],
        "energy_status": summary["energy_status"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=tuple(FFN_PRESETS), default="llama3_8b_ffn")
    parser.add_argument("--hidden-size", type=int, help="Override hidden_size (optional)")
    parser.add_argument("--intermediate-size", type=int, help="Override intermediate_size (optional)")
    parser.add_argument("--arch", choices=tuple(ARCHITECTURES), nargs="+", help="Subset of architectures to run")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32],
                        help="Batch sizes to evaluate (default: 1 8 32)")
    parser.add_argument("--decode-steps", type=int, default=1,
                        help="Number of decode steps (default: 1; >1 enables CIM gate weight pinning)")
    parser.add_argument("--include-norm-residual", action="store_true",
                        help="Wrap the SwiGLU FFN with RMSNorm and Residual add")
    add_auto_tile_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "single-chip-energy")
    args = parser.parse_args(argv)

    arches = tuple(args.arch) if args.arch else tuple(ARCHITECTURES)
    auto_tile = args.auto_tile is not False
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    csv_rows = []
    try:
        for batch in args.batches:
            print(f"\n=== Single-Chip {args.workload} | batch={batch} | steps={args.decode_steps} ===", flush=True)
            for arch in arches:
                spec = load_hardware(arch)
                report = run_single_chip_ffn(
                    arch,
                    spec,
                    workload=args.workload,
                    hidden_size=args.hidden_size,
                    intermediate_size=args.intermediate_size,
                    batch=batch,
                    decode_steps=args.decode_steps,
                    mode="timing",
                    auto_tile=auto_tile,
                    include_norm_residual=args.include_norm_residual,
                )
                s = report["summary"]
                summaries.append(s)
                csv_rows.append(_csv_row(s))
                out_file = output_dir / f"{arch}_{s['workload']}_b{batch}.json"
                write_report(report, out_file)
                print(
                    f"  {arch:7s} | t={s['elapsed_us_per_step']:7.2f} us/step | "
                    f"Dyn={s['dynamic_energy_mj_per_token']:6.3f} mJ/tok | "
                    f"Leak={s['onchip_leakage_mj_per_token']:6.3f} mJ/tok | "
                    f"Total={s['total_energy_mj_per_token']:6.3f} mJ/tok | "
                    f"EE_dyn={s['effective_tops_per_w_dynamic']:6.3f} | "
                    f"EE_tot={s['effective_tops_per_w_total']:6.3f} TOPS/W | "
                    f"P={s['average_total_power_w']:5.2f} W",
                    flush=True,
                )
    except BlockCapacityError as exc:
        parser.exit(2, json.dumps(dict(status="insufficient_capacity", **exc.to_dict())) + "\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Single-chip energy simulation failed: {exc}\n")

    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved single-chip energy reports to: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
