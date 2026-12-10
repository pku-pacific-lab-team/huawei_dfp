"""Compare the delivered system CLI with the independently captured reference matrix."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.run_models import main
from src.runtime.operator_cli import main as run_operator
from scripts.phase2_area import report_estimate
from src.models.chip import load_hardware


class DeliveryTest(unittest.TestCase):
    def test_decode_reference_matrix(self):
        reference = json.loads(Path(__file__).with_name("fixtures").joinpath("decode_reference.json").read_bytes())
        self.assertEqual(len(reference), 8)
        with TemporaryDirectory() as temp:
            for row in reference:
                folder = Path(temp) / row["architecture"] / row["model"]
                with self.subTest(model=row["model"], architecture=row["architecture"]), redirect_stdout(io.StringIO()):
                    main([row["model"], row["architecture"], "--length", "128", "--output-dir", str(folder)])
                    self.assertEqual({p.name for p in folder.iterdir()}, {"summary.csv", "summary.json"})
                    result = json.loads((folder / "summary.json").read_bytes())
                    self.assertEqual(result["active_chips"], row["active_chips"])
                    self.assertEqual(result["useful_ops"], 2 * row["macs"])
                    self.assertEqual(result["system_us"], row["system_ns"] / 1000)
                    self.assertEqual(result["chip_dynamic_j"], row["dynamic_pj"] * 1e-12)
                    self.assertEqual(result["dynamic_j"], row["system_dynamic_j"])

    def test_operator_summary_and_opt_in_diagnostics(self):
        with TemporaryDirectory() as directory:
            for arch in ("ascend", "tpu", "tsp", "cim_tsp"):
                folder = Path(directory) / arch
                with self.subTest(architecture=arch), redirect_stdout(io.StringIO()):
                    run_operator(arch, ["--output-dir", str(folder)])
                    self.assertEqual({p.name for p in folder.iterdir()}, {"summary.json", "summary.csv"})
                    summary = json.loads((folder / "summary.json").read_bytes())
                    self.assertEqual(summary["useful_ops"], 2 * 512 * 256 * 512)
                    self.assertGreater(summary["dynamic_energy_pj"], 0)
                    run_operator(arch, ["--workload", "operators/fp32_add.json", "--mode", "count",
                                        "--detail", "--output-dir", str(folder)])
                    diagnostic = json.loads((folder / "operator.json").read_bytes())
                    self.assertTrue(diagnostic["result"]["action_counts"])
                    self.assertNotIn("cycles", json.loads((folder / "summary.json").read_bytes()))

    def test_full_model_summary_without_replay(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            main(["llama3_70b", "tpu", "--level", "model", "--scope", "full", "--length", "128",
                  "--output-dir", directory])
            summary = json.loads((Path(directory) / "summary.json").read_bytes())
            self.assertGreater(summary["compute_us"], 0)
            self.assertGreater(summary["ffn_dynamic_j"], 0)
            self.assertNotIn("system_us", summary)

    def test_report_only_macro_reference(self):
        hardware = load_hardware("cim_tsp")
        point = dict(process_nm=12, clock_hz=1e9)
        estimate = report_estimate(hardware, point)
        self.assertAlmostEqual(estimate["tops_per_mm2"], 13.0)
        self.assertAlmostEqual(estimate["at_reference_clock_tops_per_mm2"], 10.4)
        for field, invalid in (("clock_hz", 0), ("weight_bits", True), ("tops_per_mm2", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report_estimate(hardware, point, reference={**estimate["reference"], field: invalid})
