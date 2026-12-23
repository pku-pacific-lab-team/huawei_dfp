"""Unit and integration tests for NVIDIA A100 SXM4 80GB (12 nm / 1 GHz / INT8 dense)."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from src.hardware.gpu import GPUSpec
from src.models.chip import chip_resources, load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.energy import operator_energy
from src.models.llama_model import run_llama_model
from src.models.single_chip_energy import run_single_chip_ffn
from src.operators import Gemm, RMSNorm, Softmax, TensorSpec, Vector
from src.operators.blocks import SwiGLUFFN
from src.runtime.blocks import simulate_block
from src.runtime.operator_cli import main as operator_cli_main
from src.runtime.simulation import simulate_composite, simulate_gemm, simulate_vector
from src.system.energy import LinkTraffic, summarize_system_energy
from src.system.placement import high_compute_stages, place, replay_capacity
from src.system.replay import Replay
from src.system.report import communication_counts
from src.system.topology import load_config


class A100ArchitectureTest(unittest.TestCase):
    def setUp(self):
        self.spec = load_hardware("a100")

    def test_spec_and_derived_peaks(self):
        self.assertIsInstance(self.spec, GPUSpec)
        self.assertEqual(self.spec.architecture, "a100")
        self.assertEqual(self.spec.architectural_sms, 108)
        self.assertEqual(self.spec.macs_per_cycle, 2048)
        self.assertEqual(self.spec.capacities, {"SMEM": 167936, "RF": 262144})
        self.assertEqual(self.spec.chip["l2_bytes"], 41943040)
        self.assertEqual(self.spec.chip["l2_bytes_per_cycle"], 3617)
        self.assertEqual(self.spec.chip["hbm_usable_bytes"], 80_000_000_000)
        self.assertEqual(self.spec.chip["hbm_bandwidth_bytes_per_second"], 2_039_000_000_000)
        # 108 SMs * 2048 MAC/cycle * 2 ops/MAC * 1 GHz = 442.368 TOPS
        self.assertAlmostEqual(self.spec.derived()["chip_int8_peak_tops"], 442.368, places=6)
        # 64 FP32 / 64 INT32 ALUs per SM -> cost 1 for both
        self.assertEqual(self.spec.vector_service_cycles({"fp32_add": 64}), 1)
        self.assertEqual(self.spec.vector_service_cycles({"int32_add": 64}), 1)
        self.assertEqual(self.spec.vector_service_cycles({"fp32_exp": 64}), 15)
        self.assertEqual(self.spec.vector_service_cycles({"fp32_rsqrt": 64}), 12)
        res = chip_resources("a100", self.spec)
        self.assertEqual(res["unit"], "sm")
        self.assertEqual(res["units_per_chip"], 108)

    def test_gemm_vector_composite_block_and_cli(self):
        gemm = simulate_gemm(Gemm(1, 4096, 32), "a100", self.spec, mode="timing")
        energy, missing = operator_energy("a100", gemm.action_ledger.counts_dict())
        self.assertEqual(missing, [])
        self.assertGreater(energy, 0.0)
        self.assertGreater(gemm.cycle_count, 0)

        vec = simulate_vector(
            Vector("int32_add", (TensorSpec("a", (256,), "INT32"), TensorSpec("b", (256,), "INT32"))),
            "a100", self.spec, mode="timing",
        )
        _, missing = operator_energy("a100", vec.action_ledger.counts_dict())
        self.assertEqual(missing, [])

        x = TensorSpec("x", (2, 128), "FP32")
        for comp in (RMSNorm(x, TensorSpec("w", (128,), "FP32")), Softmax(x)):
            r = simulate_composite(comp, "a100", self.spec, mode="timing")
            _, missing = operator_energy("a100", r.action_ledger.counts_dict())
            self.assertEqual(missing, [])

        ffn = SwiGLUFFN(
            TensorSpec("x", (1, 128), "INT8"),
            TensorSpec("wg", (128, 256), "INT8"),
            TensorSpec("wu", (128, 256), "INT8"),
            TensorSpec("wd", (256, 128), "INT8"),
        )
        ffn_res = simulate_block(ffn, "a100", self.spec, mode="timing")
        _, missing = operator_energy("a100", ffn_res.action_ledger.counts_dict())
        self.assertEqual(missing, [])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "a100_gemm"
            operator_cli_main("a100", ["--workload", "tiny_gemm.json", "--output-dir", str(out_dir)])
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["architecture"], "a100")
            self.assertEqual(summary["energy_status"], "available")

    def test_single_chip_ffn_and_8_64_gpu_system_replay(self):
        for workload in ("llama3_8b_ffn", "deepseek_r1_expert_ffn"):
            rep = run_single_chip_ffn("a100", self.spec, workload=workload, batch=1, decode_steps=1, auto_tile=True)
            self.assertEqual(rep["summary"]["energy_status"], "available")
            self.assertEqual(rep["energy"]["unavailable_actions"], [])

        net = load_config("a100")
        self.assertEqual(net["bandwidth"]["nvlink"]["value"], 300)
        self.assertEqual(net["bandwidth"]["ib"]["value"], 25)
        self.assertEqual(net["parameters"]["ib_flight_ns"]["value"], 1000)

        for chips in (8, 64):
            req_l = DecodeRequest.for_model("llama3_70b", batch=1, sequence_length=512, decode_steps=1)
            stages_l = high_compute_stages("llama3_70b", "a100", backbone=True, hbm_chips=chips)
            rep_l = run_llama_model(req_l, "a100", self.spec, stages=stages_l, backbone=True, auto_tile=True)
            fabric, slots, _ = place(rep_l, net)
            traffic = LinkTraffic(fabric, slots)
            flights = {}
            def record(row):
                traffic.record(row)
                if row.get("action") == "hop":
                    flights.setdefault(row["medium"], row["finish_ns"] - row["start_ns"] - row["serialization_ns"])
            replay = Replay(rep_l, rep_l["communication_events"], fabric, slots).run(record, breakdown=True)
            self.assertAlmostEqual(flights["nvlink"], 80.0, places=6)
            if chips == 64:
                self.assertAlmostEqual(flights["ib"], 1000.0, places=6)
            cap = replay_capacity(rep_l, slots, fabric, rep_l["communication_events"], replay)
            counts = communication_counts(replay, False)
            energy = summarize_system_energy(rep_l, counts, traffic, cap["level"], replay["system_ns"])
            self.assertEqual(energy["status"], "available")
            self.assertTrue(math.isclose(sum(replay["critical_path_ns"].values()), replay["system_ns"]))

            req_d = DecodeRequest.for_model("deepseek_r1", batch=1, sequence_length=2048, decode_steps=1)
            stages_d = high_compute_stages("deepseek_r1", "a100", backbone=True, hbm_chips=chips)
            rep_d = run_deepseek_model(req_d, "a100", self.spec, stages=stages_d, backbone=True, auto_tile=True)
            fabric_d, slots_d, _ = place(rep_d, net)
            traffic_d = LinkTraffic(fabric_d, slots_d)
            replay_d = Replay(rep_d, rep_d["communication_events"], fabric_d, slots_d).run(traffic_d.record, breakdown=True)
            cap_d = replay_capacity(rep_d, slots_d, fabric_d, rep_d["communication_events"], replay_d)
            counts_d = communication_counts(replay_d, False)
            energy_d = summarize_system_energy(rep_d, counts_d, traffic_d, cap_d["level"], replay_d["system_ns"])
            self.assertEqual(energy_d["status"], "available")


if __name__ == "__main__":
    unittest.main()
