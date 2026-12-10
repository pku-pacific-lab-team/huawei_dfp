import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_reports import _lock_report_paths, write_model_reports


REPORT = dict(schema_version=1, model="m", source={}, architecture="tpu", mode="count",
              request={"batch": 1}, stages=[], communication_events=[])


class ModelReportWritingTest(unittest.TestCase):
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
