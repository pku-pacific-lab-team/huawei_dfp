import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import verify_issue4
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.energy import PROFILE_DIR
from src.models.llama_model import run_llama_model
from src.runtime.model_cli import _lock_report_paths, write_model_reports


ROOT = Path(__file__).resolve().parents[2]
REPORT = dict(schema_version=1, model="m", source={}, architecture="tpu", mode="count",
              request={"batch": 1}, stages=[], communication_events=[])


class ModelCliTest(unittest.TestCase):
    def test_python_tsp_reports_match_runtime_capacity_and_clock(self):
        request = DecodeRequest(1, 3, 1)
        for arch in ("tsp", "cim_tsp"):
            spec = load_hardware(arch)
            native = spec.native_reference_spec if arch == "cim_tsp" else spec
            native.mem_total_bytes -= 1000 * native.mem_n_slices
            native.clock_freq_ghz = 1.25
            for run in (run_llama_model, run_deepseek_model):
                with self.subTest(arch=arch, model=run.__name__), tempfile.TemporaryDirectory() as temp:
                    report = run(request, arch, spec, mode="timing")
                    compute, comm = Path(temp) / "compute.json", Path(temp) / "communication.json"
                    write_model_reports(report, compute, comm)
                    config = json.loads(compute.read_bytes())["configuration"]
                    self.assertEqual(json.loads(comm.read_bytes())["configuration"], config)
                    hw = config["hardware"]["shared_system"] if arch == "cim_tsp" else config["hardware"]
                    self.assertEqual(hw["usable_mem_bytes"], native.mem_total_bytes)
                    self.assertEqual(hw["clock_ghz"], native.clock_freq_ghz)
                    for profile in report["profiles"].values():
                        self.assertEqual(profile["capacity"]["capacity_bytes"], hw["usable_mem_bytes"])
                        self.assertEqual(profile["local_compute_seconds"],
                                         profile["local_compute_cycles"] / (hw["clock_ghz"] * 1e9))

    def test_custom_execution_profiles_in_timing_and_tile_search(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            shutil.copytree(ROOT / "configs/execution", folder / "execution")
            hardware = folder / "custom-tpu.json"
            profile = json.loads((ROOT / "configs/hardware/tpu_v4_reference.json").read_bytes())
            bandwidth = profile["parameters"]["hbm_bandwidth_bytes_per_second"]["value"] // 2
            profile["parameters"]["hbm_bandwidth_bytes_per_second"]["value"] = bandwidth
            hardware.write_text(json.dumps(profile), encoding="utf-8")
            output = folder / "report.json"
            cmd = [sys.executable, str(ROOT / "tpu.py"), "--model", "llama3_70b",
                   "--config-dir", str(folder), "--hardware", str(hardware),
                   "--sequence-length", "3", "--decode-steps", "1", "--output", str(output)]

            def run(*options):
                subprocess.run([*cmd, *options], check=True, capture_output=True)
                report = json.loads(output.read_bytes())
                network = json.loads(output.with_suffix(".communication.json").read_bytes())
                self.assertEqual(report["configuration"], network["configuration"])
                return report

            def cast_cycles(report):
                profile = report["chips"][0]["steps"][0]["block"]
                return next(n["local_compute_cycles"] for n in report["profiles"][profile]["nodes"]
                            if n["id"] == "attention_norm.to_fp32")

            default = run()
            config = default["configuration"]
            self.assertEqual(config["hardware"]["hbm_bandwidth_bytes_per_second"], bandwidth)
            self.assertEqual(default["resources"]["chip_bandwidth"]["hbm_bytes_per_second"], bandwidth)
            self.assertIsNone(config["routing"])
            block = folder / "execution/blocks.json"
            profile = json.loads(block.read_bytes())
            self.assertEqual(config["execution"]["blocks"]["parameters"]["to_fp32_cost"],
                             profile["parameters"]["to_fp32_cost"]["value"])
            profile["parameters"]["to_fp32_cost"]["value"] = 1_000_000
            block.write_text(json.dumps(profile), encoding="utf-8")
            custom = run()
            self.assertGreater(cast_cycles(custom), cast_cycles(default))
            vector = folder / "execution/vector.json"
            profile = json.loads(vector.read_bytes())
            profile["policies"]["tpu"]["transfer_startup_cycles"] = 100
            vector.write_text(json.dumps(profile), encoding="utf-8")
            timed, tuned = run("--no-auto-tile"), run()
            execution = timed["configuration"]["execution"]
            self.assertEqual(execution["blocks"]["parameters"]["to_fp32_cost"], 1_000_000)
            self.assertEqual(execution["vector"]["policy"]["transfer_startup_cycles"], 100)
            self.assertEqual(tuned["configuration"], timed["configuration"])
            self.assertGreater(cast_cycles(timed), cast_cycles(custom))
            cycles = sum(c["steps"][0]["local_compute_cycles"] for c in timed["chips"])
            self.assertEqual(tuned["tile_search"]["baseline"]["critical_path_cycles"], cycles)
            self.assertEqual(tuned["step_totals"], default["step_totals"])

    def test_energy_profile_override_preserves_decode_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            default, network = verify_issue4.invoke("tpu", "llama3_70b", folder / "default.json", "timing",
                                                    "--sequence-length", "3", "--decode-steps", "1")
            profile = json.loads((PROFILE_DIR / "tpu.json").read_bytes())
            for row in profile["coefficients"]:
                row["value"] *= 2
            override = folder / "energy.json"
            override.write_text(json.dumps(profile), encoding="utf-8")
            custom, custom_network = verify_issue4.invoke(
                "tpu", "llama3_70b", folder / "custom.json", "timing", "--sequence-length", "3",
                "--decode-steps", "1", "--coefficient-profile", str(override),
            )
            default_energy, custom_energy = default.pop("energy"), custom.pop("energy")
            default_operators, custom_operators = default.pop("by_operator"), custom.pop("by_operator")
            self.assertEqual(default_operators.keys(), custom_operators.keys())
            for group in default_operators:
                before, after = default_operators[group], custom_operators[group]
                self.assertEqual(after.pop("modeled_dynamic_energy_pj"), 2 * before.pop("modeled_dynamic_energy_pj"))
                self.assertEqual(before, after)
            self.assertEqual(default, custom)
            self.assertEqual(network, custom_network)
            self.assertEqual(custom_energy["modeled_dynamic_energy_pj"],
                             2 * default_energy["modeled_dynamic_energy_pj"])

    def test_custom_routing_in_communication_report(self):
        base = [list(range(8))]
        override = [[0, 1, 2, 3, 32, 33, 34, 35]]
        scenario = {"assignments": base, "overrides": [{"step": 1, "layer": 3, "assignments": override}]}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            route = folder / "route.json"
            route.write_text(json.dumps(scenario), encoding="utf-8")
            report, network = verify_issue4.invoke("tpu", "deepseek_r1", folder / "compute.json", "count",
                                                   "--sequence-length", "3", "--routing", str(route))
        self.assertEqual(network["configuration"], report["configuration"])
        self.assertEqual(network["configuration"]["routing"], scenario)
        ledger = report["routing"]
        self.assertEqual(ledger["step.0/layer.3"]["assignments"], base)
        self.assertEqual(ledger["step.1/layer.3"]["assignments"], override)
        self.assertEqual(ledger["step.1/layer.4"]["assignments"], base)

    def test_failed_pair_restores_both_reports(self):
        replace = Path.replace
        with tempfile.TemporaryDirectory() as folder:
            compute, comm = (Path(folder) / name for name in ("compute", "comm"))

            def fail_second(src, dest):
                if dest == compute:
                    raise PermissionError("second replacement failed")
                return replace(src, dest)

            for old_comm in (False, True):
                for old_compute in (False, True):
                    expected = {}
                    for path, exists in ((comm, old_comm), (compute, old_compute)):
                        if exists:
                            expected[path] = b"previous " + path.name.encode()
                            path.write_bytes(expected[path])
                    with patch.object(Path, "replace", fail_second), self.assertRaises(PermissionError):
                        write_model_reports(REPORT, compute, comm)
                    self.assertEqual({p: p.read_bytes() for p in Path(folder).iterdir()}, expected)
                    for path in expected:
                        path.unlink()

    @unittest.skipUnless(os.name == "nt", "Windows read-only replacement semantics")
    def test_read_only_compute_file_preserves_communication(self):
        with tempfile.TemporaryDirectory() as folder:
            compute, comm = (Path(folder) / name for name in ("compute", "comm"))
            compute.write_bytes(b"compute1")
            comm.write_bytes(b"comm1")
            compute.chmod(stat.S_IREAD)
            try:
                with self.assertRaises(PermissionError):
                    write_model_reports(REPORT, compute, comm)
                self.assertEqual((compute.read_bytes(), comm.read_bytes()), (b"compute1", b"comm1"))
            finally:
                compute.chmod(stat.S_IREAD | stat.S_IWRITE)

    @unittest.skipUnless(os.name == "nt", "Windows delete-on-close publisher locks")
    def test_second_publisher_can_retry_after_contention(self):
        with tempfile.TemporaryDirectory() as folder:
            compute, comm = (Path(folder) / name for name in ("compute", "comm"))
            with _lock_report_paths([compute]), self.assertRaises(OSError):
                write_model_reports(REPORT, compute, comm)
            self.assertEqual(list(Path(folder).iterdir()), [])
            write_model_reports(REPORT, compute, comm)
            self.assertEqual(json.loads(comm.read_bytes())["request"], json.loads(compute.read_bytes())["request"])

    def test_issue4_refuses_other_evidence_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(verify_issue4, "ROOT", root), patch.object(verify_issue4, "run_tests") as writer:
                for target in ("validation", "validation/issue2", "validation/issue2/run",
                               "validation/issue3", "validation/issue3/run/retry"):
                    with self.subTest(target=target), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        verify_issue4.main(["--output-dir", str(root / target)])
                    writer.assert_not_called()
                self.assertEqual(list(root.iterdir()), [])

    def test_issue4_snapshot_identifies_content_without_git(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "configs/models/llama3_70b.json"
            profile.parent.mkdir(parents=True)
            profile.write_bytes(b"{}\r\n")
            before = verify_issue4.source_snapshot(root)
            self.assertEqual(verify_issue4.git_version(root), {"git_commit": None, "git_dirty": None})
            self.assertEqual(set(before["files"]), {"configs/models/llama3_70b.json"})
            profile.write_bytes(b"{}\n")
            (profile.parent / "acceptance.json").write_text("{}")
            self.assertEqual(verify_issue4.source_snapshot(root), before)
            profile.unlink()
            self.assertNotEqual(verify_issue4.source_snapshot(root)["sha256"], before["sha256"])

    def test_issue4_rejects_source_changes_during_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "results"
            source = root / "tpu.py"
            source.write_text("# original")

            def run_case(*args):
                source.write_text("# edited")
                return {}, []

            with (patch.object(verify_issue4, "ROOT", root), patch.object(verify_issue4, "discover"),
                  patch.object(verify_issue4, "run_tests", return_value=(None, {"passed": 1}, True)),
                  patch.object(verify_issue4, "case", side_effect=run_case),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(verify_issue4.main(["--output-dir", str(out)]), 1)
            report = json.loads((out / "acceptance.json").read_bytes())
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["snapshot_unchanged_during_run"])
            self.assertNotEqual(report["source_version"]["sha256"], verify_issue4.source_snapshot(root)["sha256"])
