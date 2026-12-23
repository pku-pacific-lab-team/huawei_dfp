"""Unit tests for single-chip SwiGLU FFN energy comparison across the four architectures."""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_single_chip_energy import main as run_cli
from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.single_chip_energy import FFN_PRESETS, run_single_chip_ffn


class SingleChipEnergyTest(unittest.TestCase):
    def test_llama3_8b_ffn_runs_and_reconciles_energy_on_all_four_architectures(self):
        expected_macs = 3 * 1 * 4096 * 14336
        expected_ops = 2 * expected_macs
        results = {}
        for arch in ("ascend", "tpu", "tsp", "cim_tsp"):
            with self.subTest(arch=arch):
                report = run_single_chip_ffn(arch, load_hardware(arch), workload="llama3_8b_ffn",
                                             batch=1, decode_steps=1, auto_tile=True)
                s = report["summary"]
                en = report["energy"]
                self.assertEqual(s["active_chips"], 1)
                self.assertEqual(s["clock_hz"], 1e9)
                self.assertEqual(s["logical_useful_macs"], expected_macs)
                self.assertEqual(s["logical_useful_ops"], expected_ops)
                self.assertEqual(s["energy_status"], "available")
                self.assertEqual(en["unavailable_actions"], [])
                self.assertNotIn("onchip_leakage", en)
                self.assertNotIn("onchip_leakage_mj_per_token", s)
                self.assertAlmostEqual(
                    s["effective_tops_per_w"],
                    (expected_ops * 1e-12) / (s["dynamic_energy_mj"] * 1e-3),
                )
                self.assertAlmostEqual(
                    s["tokens_per_joule"],
                    1000.0 / s["dynamic_energy_mj_per_token"],
                )
                results[arch] = s
        # At 12nm / 1GHz on 1 chip, CIM-TSP should beat native TSP, and both should beat HBM chips.
        self.assertGreater(results["cim_tsp"]["effective_tops_per_w"],
                           results["tsp"]["effective_tops_per_w"])
        self.assertGreater(results["tsp"]["effective_tops_per_w"],
                           results["ascend"]["effective_tops_per_w"])
        self.assertGreater(results["tsp"]["effective_tops_per_w"],
                           results["tpu"]["effective_tops_per_w"])

    def test_70b_ffn_exceeds_single_tsp_chip_capacity(self):
        for arch in ("tsp", "cim_tsp"):
            with self.subTest(arch=arch), self.assertRaises(BlockCapacityError):
                run_single_chip_ffn(arch, load_hardware(arch), workload=None,
                                    hidden_size=8192, intermediate_size=28672,
                                    batch=1, decode_steps=1, auto_tile=False)

    def test_include_norm_residual_and_reload_weights_each_step(self):
        report = run_single_chip_ffn("cim_tsp", load_hardware("cim_tsp"),
                                     workload="deepseek_r1_expert_ffn",
                                     batch=1, decode_steps=2, auto_tile=True,
                                     include_norm_residual=True)
        self.assertIn("rmsnorm", report["by_operator"])
        self.assertIn("residual", report["by_operator"])
        steps = report["energy"]["by_step"]
        self.assertEqual(len(steps), 2)
        first, second = report["chips"][0]["steps"]
        self.assertGreater(first["local_compute_cycles"], 0)
        self.assertEqual(first["local_compute_cycles"], second["local_compute_cycles"])
        self.assertGreater(steps[0]["modeled_dynamic_energy_pj"], 0)
        self.assertEqual(steps[0]["modeled_dynamic_energy_pj"], steps[1]["modeled_dynamic_energy_pj"])

    def test_default_output_separates_the_two_report_workloads(self):
        with tempfile.TemporaryDirectory() as temp, patch("scripts.run_single_chip_energy.ROOT", Path(temp)):
            for workload in FFN_PRESETS:
                with self.subTest(workload=workload), redirect_stdout(io.StringIO()):
                    out = run_cli(["--workload", workload, "--arch", "cim_tsp", "--batches", "1",
                                   "--hidden-size", "64", "--intermediate-size", "64"])
                    self.assertEqual(out, Path(temp) / "results" / "phase2" / "energy" / workload)
                    self.assertTrue((out / "summary.json").is_file())

    def test_cli_generates_summary_csv_and_json(self):
        with tempfile.TemporaryDirectory() as temp:
            out_dir = Path(temp) / "single_chip"
            with redirect_stdout(io.StringIO()):
                returned = run_cli([
                    "--workload", "deepseek_r1_expert_ffn",
                    "--arch", "ascend", "cim_tsp",
                    "--batches", "1", "8",
                    "--output-dir", str(out_dir),
                ])
            self.assertEqual(returned, out_dir.resolve())
            self.assertTrue((out_dir / "summary.csv").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            with (out_dir / "summary.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual({(r["architecture"], int(r["batch"])) for r in rows},
                             {("ascend", 1), ("ascend", 8), ("cim_tsp", 1), ("cim_tsp", 8)})
            self.assertEqual(len(FFN_PRESETS), 2)

    def test_shared_l2_deduplicates_activation_hbm_reads_across_cores(self):
        # At batch=64 on LLaMA3-8B FFN, input A (256 KiB / 896 KiB) easily fits in shared L2
        # (32/40/50 MiB), so chip-wide HBM read for each projection equals 1*A + 1*B, not U*A + B.
        for arch in ("ascend", "a100", "h100"):
            with self.subTest(arch=arch):
                report = run_single_chip_ffn(arch, load_hardware(arch), workload="llama3_8b_ffn",
                                             batch=64, decode_steps=1, auto_tile=True)
                nodes = {n["id"]: n for n in report["profiles"]["p0"]["nodes"]}
                self.assertEqual(nodes["ffn.gate"]["action_counts"]["hbm_read_bytes"]["count"],
                                 64 * 4096 + 4096 * 14336)
                self.assertEqual(nodes["ffn.down"]["action_counts"]["hbm_read_bytes"]["count"],
                                 64 * 14336 + 14336 * 4096)
                self.assertGreater(nodes["ffn.down"]["action_counts"]["l2_read_bytes"]["count"],
                                   nodes["ffn.down"]["action_counts"]["hbm_read_bytes"]["count"])


if __name__ == "__main__":
    unittest.main()
