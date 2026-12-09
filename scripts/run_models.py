"""Run four-architecture Decode simulations and plot network-inclusive system latency."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.chip import load_hardware
from src.models.config import DecodeRequest, load_model
from src.models.deepseek_placement import compact_tsp_stages
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_chart import refresh_cycle_chart, ARCHITECTURES, MODELS, report_filename
from src.runtime.model_cli import add_auto_tile_argument, write_model_reports
from src.system.placement import compact_full_stages, high_compute_stages
from src.system.report import plot_system_matrices, publish_case, snapshot, summarize
from src.system.topology import CONFIG_DIR, load_config


SIMULATORS = {"llama3_70b": run_llama_model, "deepseek_r1": run_deepseek_model}
PLACEMENT_PROFILES = ("min_chips", "high_compute")


def latest_matrix(root, scope):
    for summary in sorted((root / scope).glob("*/summary.csv"), reverse=True):
        folder = summary.parent
        cases = [folder / arch / model / "system.json" for arch in ARCHITECTURES for model in MODELS]
        if not all(path.is_file() for path in cases):
            continue
        for path in cases:
            case = json.loads(path.read_bytes())
            auto_tile = case["summary"].get("auto_tile")
            if auto_tile is None:
                compute = folder / case["provenance"]["inputs"][0]["path"]
                auto_tile = "tile_search" in json.loads(compute.read_bytes())
            if not auto_tile:
                break
        else:
            return folder
    raise ValueError(f"No complete auto-tiled {scope} system matrix under {root}")


def system_matrix(args):
    scope = "backbone" if args.backbone else "full"
    parent = (args.output_dir or ROOT / "results" / "issue6").resolve() / scope
    parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    dest = parent / run_id
    source = snapshot(ROOT)
    override = json.loads(args.mapping.read_bytes()) if args.mapping else None
    plan_stages = None
    if args.plan:
        plan_stages = json.loads(args.plan.read_text(encoding="utf-8-sig"))
        if not isinstance(plan_stages, list):
            raise ValueError("Expected a JSON list of PP stages in --plan")
    has_uniform = any(v is not None for v in (args.pp, args.tp, args.ep, args.etp))
    custom_placement = args.placement_profile == "high_compute" or bool(args.plan) or has_uniform
    search_budget = (args.search_budget if args.search_budget is not None
                     else (0 if args.latency_only or custom_placement else 4))
    auto_tile = args.auto_tile is not False
    rows = []
    with TemporaryDirectory(dir=parent) as scratch:
        work = Path(scratch) / run_id
        work.mkdir()
        for arch in ([args.arch] if args.arch else ARCHITECTURES):
            spec = load_hardware(arch)
            config = load_config(arch, args.config_dir)
            for model in ([args.model] if args.model else MODELS):
                filename = report_filename(arch, model, "timing", args.backbone, auto_tile)
                if args.input_dir:
                    pair = args.input_dir.resolve() / filename
                    if args.auto_tile is None and not pair.exists():
                        legacy = pair.with_name(report_filename(arch, model, "timing", args.backbone, False))
                        if legacy.is_file():
                            pair = legacy
                else:
                    pair = work / "inputs" / filename
                    request = DecodeRequest.for_model(model, args.batch or 1, args.sequence_length, args.decode_steps or 2)
                    sim_kwargs = dict(backbone=args.backbone, auto_tile=auto_tile)
                    if plan_stages is not None:
                        sim_kwargs["stages"] = plan_stages
                    elif has_uniform:
                        sim_kwargs.update(pp=args.pp, tp=args.tp)
                        if model == "deepseek_r1":
                            sim_kwargs.update(ep=args.ep, etp=args.etp)
                    elif (args.placement_profile == "min_chips" and args.backbone and model == "deepseek_r1"
                          and arch in ("tsp", "tsp_cim")):
                        sim_kwargs["stages"] = compact_tsp_stages(load_model(model), backbone=True)
                    elif args.placement_profile == "high_compute":
                        sim_kwargs["stages"] = high_compute_stages(model, arch, backbone=args.backbone)
                    else:
                        sim_kwargs["stages"] = None if args.backbone else compact_full_stages(model, arch)
                    report = SIMULATORS[model](request, arch, spec, **sim_kwargs)
                    write_model_reports(report, pair, pair.with_suffix(".communication.json"))
                    del report
                provenance = dict(**source, run_id=run_id, input_origin=("external_pair_no_source_snapshot"
                                  if args.input_dir else "generated_in_same_worktree"))
                row = publish_case(work/arch/model, pair, config, provenance, arch, model, scope,
                                   mapping=override, chip_budget=args.chip_budget, search_budget=search_budget,
                                   simulate=SIMULATORS[model], hardware=spec, latency_only=args.latency_only)
                rows.append(row)
                if args.latency_only and row["system_us_per_step"] is not None:
                    print(f"{arch} | {model} | chips={row['active_chips']} | "
                          f"comp={row['compute_us_per_step']:.2f} us | comm+={row['added_us_per_step']:.2f} us | "
                          f"sys={row['system_us_per_step']:.2f} us ({row['steps_per_second']:.1f} steps/s)", flush=True)
                else:
                    print(f"{arch} | {model} | {row['system_us_per_step']} us/step", flush=True)
        summarize(work, rows)
        if snapshot(ROOT)["source_sha256"] != source["source_sha256"]:
            raise ValueError("Simulation sources changed during matrix run")
        work.rename(dest)
    print(dest, flush=True)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", action="store_true", help="Run the LLaMA 80-layer and DeepSeek 4-MoE-layer presets")
    add_auto_tile_argument(parser)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--system", action="store_true", help="Replay physical communication")
    mode.add_argument("--plot-system", nargs="*", type=Path, metavar="RUN_DIR",
                      help="Plot both system matrices and the layer-scaled comparison. "
                           "Defaults to the latest complete auto-tiled matrices; optionally give backbone and full run directories.")
    parser.add_argument("--arch", choices=ARCHITECTURES)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--decode-steps", type=int)
    parser.add_argument("--mapping", type=Path, help="Single-case JSON object mapping rank IDs to slots")
    parser.add_argument("--placement-profile", choices=PLACEMENT_PROFILES,
                        help="Default uses model presets; min_chips selects the compact placement, high_compute uses 64-chip Ascend/TPU")
    parser.add_argument("--plan", type=Path, help="Single-case JSON list of PP stages with layers and chip IDs")
    parser.add_argument("--pp", type=int, help="Uniform pipeline-parallel degree (single-case override)")
    parser.add_argument("--tp", type=int, help="Uniform tensor-parallel degree (single-case override)")
    parser.add_argument("--ep", type=int, help="Uniform expert-parallel degree for DeepSeek-R1 (single-case override)")
    parser.add_argument("--etp", type=int, help="Uniform expert tensor-parallel degree for DeepSeek-R1 (single-case override)")
    parser.add_argument("--latency-only", action="store_true",
                        help="Decouple system latency replay from energy accounting and omit energy metrics")
    parser.add_argument("--chip-budget", type=int, help="Maximum active chips per case")
    parser.add_argument("--search-budget", type=int, default=None, help="Maximum alternate capacity trials per case")
    parser.add_argument("--input-dir", type=Path, help="Reuse existing pairs of Issue #4 timing reports")
    args = parser.parse_args(argv)
    request_options = (args.batch, args.sequence_length, args.decode_steps)
    if any(v is not None for v in request_options):
        if not args.system or args.input_dir:
            parser.error("Request overrides require --system with freshly generated inputs")
        if any(v is not None and v < 1 for v in request_options):
            parser.error("Request parameters must be positive")
    has_uniform = any(v is not None for v in (args.pp, args.tp, args.ep, args.etp))
    has_placement_override = args.placement_profile == "high_compute" or bool(args.plan) or has_uniform
    if args.plot_system is not None:
        if (args.backbone or args.arch or args.model or args.auto_tile is not None or args.input_dir or args.mapping
                or args.chip_budget is not None or has_placement_override or args.latency_only):
            parser.error("--plot-system reads two existing matrices; simulation options require --system")
        if len(args.plot_system) not in (0, 2):
            parser.error("--plot-system accepts either zero directories or two (backbone then full)")
        output = (args.output_dir or ROOT / "results" / "issue6").resolve()
        try:
            folders = args.plot_system or [latest_matrix(output, s) for s in ("backbone", "full")]
            charts = plot_system_matrices(output, *folders)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        for path in charts:
            print(path)
        return charts
    if args.system:
        if args.mapping and not (args.arch and args.model):
            parser.error("--mapping requires one --arch and --model")
        if args.plan and has_uniform:
            parser.error("Use either --plan or uniform parallelism options (--pp/--tp/--ep/--etp)")
        if (args.plan or has_uniform) and not (args.arch and args.model):
            parser.error("--plan and --pp/--tp/--ep/--etp require one --arch and --model")
        if (args.plan or has_uniform) and args.placement_profile == "high_compute":
            parser.error("Cannot combine --placement-profile with --plan or --pp/--tp/--ep/--etp")
        if args.input_dir and has_placement_override:
            parser.error("Placement overrides cannot be combined with --input-dir")
        if args.model == "llama3_70b" and (args.ep is not None or args.etp is not None):
            parser.error("--ep and --etp apply only to deepseek_r1")
        if args.search_budget is not None and args.search_budget < 0:
            parser.error("--search-budget must be nonnegative")
        return system_matrix(args)
    if (args.mapping or args.input_dir or args.chip_budget is not None or args.arch or args.model
            or has_placement_override or args.latency_only):
        parser.error("System-mode options require --system")
    args.output_dir = args.output_dir or ROOT / "results" / "issue4"
    auto_tile = args.auto_tile is not False
    for arch in ARCHITECTURES:
        spec = load_hardware(arch)
        for model, simulate in (("llama3_70b", run_llama_model), ("deepseek_r1", run_deepseek_model)):
            request = DecodeRequest.for_model(model, batch=1, sequence_length=None, decode_steps=2)
            report = simulate(request, arch, spec, backbone=args.backbone, auto_tile=auto_tile)
            output = args.output_dir / report_filename(arch, model, "timing", args.backbone, auto_tile)
            write_model_reports(report, output, output.with_suffix(".communication.json"))
            print(f"{arch} | {model} | {report['critical_path_cycles']:,} cycles | {output}", flush=True)
            del report
    chart = refresh_cycle_chart(args.output_dir, backbone=args.backbone, auto_tile=auto_tile)
    if chart is None:
        parser.exit(1, "Could not plot eight comparable timing reports.\n")
    print(chart)


if __name__ == "__main__":
    main()
