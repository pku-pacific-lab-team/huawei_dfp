"""Run the four architectures and plot grouped Decode cycles for both models."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_chart import ARCHITECTURES, refresh_cycle_chart, report_filename
from src.runtime.model_cli import write_model_reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", action="store_true", help="Run the LLaMA 64-layer and DeepSeek 4-MoE-layer presets")
    parser.add_argument("--auto-tile", action="store_true", help="Compare software tiles before plotting")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "issue4")
    args = parser.parse_args(argv)
    for arch in ARCHITECTURES:
        spec = load_hardware(arch)
        for model, simulate in (("llama3_70b", run_llama_model), ("deepseek_r1", run_deepseek_model)):
            request = DecodeRequest.for_model(model, batch=1, sequence_length=None, decode_steps=2)
            report = simulate(request, arch, spec, backbone=args.backbone, auto_tile=args.auto_tile)
            output = args.output_dir / report_filename(arch, model, "timing", args.backbone, args.auto_tile)
            write_model_reports(report, output, output.with_suffix(".communication.json"))
            print(f"{arch} | {model} | {report['critical_path_cycles']:,} cycles | {output}", flush=True)
            del report
    chart = refresh_cycle_chart(args.output_dir, backbone=args.backbone, auto_tile=args.auto_tile)
    if chart is None:
        parser.exit(1, "Could not plot eight comparable timing reports.\n")
    print(chart)


if __name__ == "__main__":
    main()
