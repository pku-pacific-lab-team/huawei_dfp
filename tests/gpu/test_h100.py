"""Comprehensive unit and integration tests for NVIDIA H100 (12 nm / 1 GHz / INT8 dense)."""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
import unittest

from src.core.gpu.simulator import GPUSimulator
from src.hardware.gpu import GPUSpec
from src.models.chip import chip_resources, load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.energy import operator_energy
from src.models.llama_model import run_llama_model
from src.models.single_chip_energy import run_single_chip_ffn
from src.operators import Gemm, RMSNorm, Softmax, TensorSpec, Vector
from src.operators.attention import DecodeAttention, KVCacheSpec
from src.operators.blocks import SwiGLUFFN
from src.operators.connections import io_contract
from src.operators.mla import MLACacheSpec, MLADecodeAttention, MLASpec
from src.operators.moe import MoEExperts, MoERoutingPlan
from src.runtime.attention import simulate_attention
from src.runtime.blocks import simulate_block
from src.runtime.mla import simulate_mla_attention
from src.runtime.moe import simulate_moe_experts
from src.runtime.operator_cli import main as operator_cli_main
from src.runtime.simulation import simulate_composite, simulate_gemm, simulate_vector
from src.system.collectives import rounds
from src.system.energy import LinkTraffic, summarize_system_energy
from src.system.placement import high_compute_stages, place, replay_capacity
from src.system.replay import Replay
from src.system.report import communication_counts
from src.system.topology import Fabric, load_config
from src.utils.gpu_config import GPUConfigLoader
from src.utils.workload import Workload


class H100ConfigAndHardwareTest(unittest.TestCase):
    def test_reference_hardware_spec_and_derived_peaks(self):
        spec = GPUConfigLoader().load_hardware()
        self.assertIsInstance(spec, GPUSpec)
        self.assertEqual(spec.architecture, "h100")
        self.assertEqual(spec.clock_ghz, 1)
        self.assertEqual(spec.architectural_sms, 132)
        self.assertEqual(spec.tensor_cores_per_sm, 4)
        self.assertEqual(spec.mma_mkn, (16, 32, 8))
        self.assertEqual(spec.macs_per_cycle, 4096)
        self.assertEqual(spec.capacities, {"SMEM": 233472, "RF": 262144})
        self.assertEqual(spec.chip["l2_bytes"], 52428800)
        self.assertEqual(spec.chip["l2_bytes_per_cycle"], 6554)
        self.assertEqual(spec.chip["hbm_usable_bytes"], 80_000_000_000)
        self.assertEqual(spec.chip["hbm_bandwidth_bytes_per_second"], 3_350_000_000_000)

        derived = spec.derived()
        # 132 SMs * 4096 MAC/cycle * 2 ops/MAC * 1 GHz = 1081.344 TOPS
        self.assertAlmostEqual(derived["chip_int8_peak_tops"], 1081.344, places=6)
        self.assertEqual(derived["sm_int8_ops_per_cycle"], 8192)
        self.assertEqual(spec.vector_service_cycles({"fp32_add": 128}), 1)
        self.assertEqual(spec.vector_service_cycles({"int32_add": 128}), 2)
        self.assertEqual(spec.vector_service_cycles({"fp32_exp": 128}), 15)
        self.assertEqual(spec.vector_service_cycles({"fp32_rsqrt": 128}), 12)

        resources = chip_resources("h100", spec)
        self.assertEqual(resources["unit"], "sm")
        self.assertEqual(resources["units_per_chip"], 132)
        self.assertAlmostEqual(resources["bandwidth_per_unit"]["l2_bytes_per_cycle"], 6554 / 132)

    def test_invalid_hardware_config_rejected(self):
        raw = deepcopy(GPUConfigLoader().load_hardware().config)
        bad = deepcopy(raw)
        bad["memory"]["SMEM"]["usable_bytes"]["value"] = 300000
        with self.assertRaises(ValueError):
            GPUSpec(bad)

        bad2 = deepcopy(raw)
        bad2["execution"]["scope"] = "single_core"
        with self.assertRaises(ValueError):
            GPUSpec(bad2)


class H100KernelTest(unittest.TestCase):
    def setUp(self):
        self.spec = load_hardware("h100")

    def test_gemm_logical_payload_and_mma_padding_for_narrow_decode_tile(self):
        # Decode M=1, K=8192, N=1 (typical per-SM slice when hidden=128 across 132 SMs):
        # HBM/L2/SMEM must transfer logical bytes (no 16x blowup), while Tensor Core pads to 16x32x8.
        op = Gemm(1, 8192, 1)
        res = simulate_gemm(op, "h100", self.spec, mode="timing", include_details=True)
        self.assertEqual(res.timing_status, "analytical_estimate")
        self.assertGreater(res.cycle_count, 0)
        self.assertEqual(res.arithmetic_cycles, res.native_report["timing"]["compute_cycles"])
        self.assertLessEqual(res.arithmetic_cycles, res.cycle_count)

        actions = res.action_ledger.counts_dict()
        self.assertEqual(actions["hbm_read_bytes"]["count"], 8192 + 8192)
        self.assertEqual(actions["hbm_write_bytes"]["count"], 4)
        self.assertEqual(actions["smem_input_write_bytes"]["count"], 16384)
        self.assertEqual(actions["smem_input_read_bytes"]["count"], 16384)
        self.assertEqual(actions["smem_epilogue_write_bytes"]["count"], 4)
        self.assertEqual(actions["smem_epilogue_read_bytes"]["count"], 4)
        # MMA padding: M=1 -> 16, K=8192 -> 8192, N=1 -> 8
        self.assertEqual(actions["tensorcore_mac"]["count"], 16 * 8192 * 8)
        self.assertEqual(actions["active_tensorcore_mac"]["count"], 1 * 8192 * 8)

        # Energy billing must cover every active action with zero missing coefficients.
        energy, missing = operator_energy("h100", actions)
        self.assertEqual(missing, [])
        self.assertGreater(energy, 0.0)

        # Coverage and IO contract
        summary = res.to_dict()
        self.assertEqual(summary["coverage"]["offchip_memory"], "native_payload_counts")
        contract = io_contract(res)
        self.assertEqual(contract["inputs"][0]["location"]["memory"], "HBM")
        self.assertEqual(contract["inputs"][0]["layout"], "logical_dense")

    def test_gemm_l2_panel_reuse_reduces_hbm_reads(self):
        # Multi-output-tile GEMM (M=128, K=128, N=128 with tile 64x128x64):
        # 2x2 output tiles -> A panels reused twice, B panels reused twice in per-SM L2 (~388 KiB).
        op = Gemm(128, 128, 128)
        res = simulate_gemm(op, "h100", self.spec, mode="timing", include_details=True)
        cache = res.native_report["cache"]
        self.assertEqual(cache["hits"], 4)
        self.assertEqual(cache["misses"], 4)
        actions = res.action_ledger.counts_dict()
        self.assertEqual(actions["hbm_read_bytes"]["count"], 128 * 128 + 128 * 128)
        self.assertEqual(actions["l2_read_bytes"]["count"], 2 * (128 * 128 + 128 * 128))

    def test_gemm_count_vs_timing_action_parity(self):
        op = Gemm(32, 256, 48)
        count_res = simulate_gemm(op, "h100", self.spec, mode="count")
        timing_res = simulate_gemm(op, "h100", self.spec, mode="timing")
        self.assertIsNone(count_res.cycle_count)
        self.assertEqual(count_res.action_ledger.counts_dict(), timing_res.action_ledger.counts_dict())

    def test_vector_composite_block_attention_mla_moe_operators(self):
        # 1) Standalone Vector (all 5 ops)
        for op_name, arity, dtype in (
            ("int32_add", 2, "INT32"),
            ("fp32_add", 2, "FP32"),
            ("fp32_mul", 2, "FP32"),
            ("fp32_exp", 1, "FP32"),
            ("fp32_rsqrt", 1, "FP32"),
        ):
            inputs = tuple(TensorSpec(f"in{i}", (256,), dtype) for i in range(arity))
            res = simulate_vector(Vector(op_name, inputs), "h100", self.spec, mode="timing")
            energy, missing = operator_energy("h100", res.action_ledger.counts_dict())
            self.assertEqual(missing, [], op_name)
            self.assertGreater(energy, 0.0)
            self.assertGreater(res.cycle_count, 0)

        # 2) RMSNorm and Softmax
        x = TensorSpec("x", (2, 128), "FP32")
        w = TensorSpec("w", (128,), "FP32")
        for comp in (RMSNorm(x, w), Softmax(x)):
            res = simulate_composite(comp, "h100", self.spec, mode="timing")
            energy, missing = operator_energy("h100", res.action_ledger.counts_dict())
            self.assertEqual(missing, [])
            self.assertGreater(energy, 0.0)
            self.assertGreater(res.cycle_count, 0)

        # 3) SwiGLU FFN block
        ffn = SwiGLUFFN(
            TensorSpec("x", (1, 128), "INT8"),
            TensorSpec("wg", (128, 256), "INT8"),
            TensorSpec("wu", (128, 256), "INT8"),
            TensorSpec("wd", (256, 128), "INT8"),
        )
        ffn_res = simulate_block(ffn, "h100", self.spec, mode="timing")
        _, missing = operator_energy("h100", ffn_res.action_ledger.counts_dict())
        self.assertEqual(missing, [])

        # 4) DecodeAttention
        attn = DecodeAttention(
            TensorSpec("q", (1, 4, 1, 64), "INT8"),
            KVCacheSpec(1, 2, 64, 32, 64),
        )
        attn_res = simulate_attention(attn, "h100", self.spec, mode="timing")
        _, missing = operator_energy("h100", attn_res.action_ledger.counts_dict())
        self.assertEqual(missing, [])

        # 5) MLADecodeAttention
        dims = MLASpec(hidden_size=128, query_heads=2, q_lora_rank=64, kv_lora_rank=32,
                       qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32)
        mla = MLADecodeAttention(
            TensorSpec("qn", (1, 2, 1, 32), "INT8"),
            TensorSpec("qr", (1, 2, 1, 16), "INT8"),
            TensorSpec("wk", (2, 64, 32), "INT8"),
            dimensions=dims,
            cache=MLACacheSpec(1, 32, 16, 16, 32),
        )
        mla_res = simulate_mla_attention(mla, "h100", self.spec, mode="timing")
        _, missing = operator_energy("h100", mla_res.action_ledger.counts_dict())
        self.assertEqual(missing, [])

        # 6) MoEExperts
        moe = MoEExperts(
            TensorSpec("x", (1, 64), "INT8"),
            TensorSpec("wg", (4, 64, 128), "INT8"),
            TensorSpec("wu", (4, 64, 128), "INT8"),
            TensorSpec("wd", (4, 128, 64), "INT8"),
            routing=MoERoutingPlan(4, [[0, 2]]),
        )
        moe_res = simulate_moe_experts(moe, "h100", self.spec, mode="timing")
        _, missing = operator_energy("h100", moe_res.action_ledger.counts_dict())
        self.assertEqual(missing, [])

    def test_operator_cli_entry_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "h100_gemm"
            operator_cli_main("h100", ["--workload", "tiny_gemm.json", "--output-dir", str(out_dir), "--detail"])
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["architecture"], "h100")
            self.assertEqual(summary["energy_status"], "available")
            self.assertGreater(summary["cycles"], 0)
            self.assertTrue((out_dir / "operator.json").is_file())


class H100SingleChipAndSystemTest(unittest.TestCase):
    def test_single_chip_ffn_energy_reconciles(self):
        spec = load_hardware("h100")
        for workload in ("llama3_8b_ffn", "deepseek_r1_expert_ffn"):
            with self.subTest(workload=workload):
                report = run_single_chip_ffn("h100", spec, workload=workload, batch=1, decode_steps=1, auto_tile=True)
                s = report["summary"]
                self.assertEqual(s["architecture"], "h100")
                self.assertEqual(s["clock_hz"], 1e9)
                self.assertEqual(s["energy_status"], "available")
                self.assertEqual(report["energy"]["unavailable_actions"], [])
                self.assertGreater(s["effective_tops_per_w"], 0.0)

    def test_hgx_topology_and_rail_parallel_all_reduce_conservation(self):
        cfg = load_config("h100")
        self.assertEqual(cfg["parameters"]["flight_ns"]["value"], 80)
        self.assertEqual(cfg["parameters"]["ib_flight_ns"]["value"], 1000)
        # 8-GPU single HGX node
        fabric8 = Fabric(cfg, 8)
        self.assertEqual(fabric8.slots, 8)
        route_intra = fabric8.route(0, 7)
        self.assertEqual(len(route_intra), 2)
        self.assertTrue(all(fabric8.links[e // 2][2] == "nvlink" for e in route_intra))

        # 64-GPU 8-node HGX cluster on 1 NDR IB leaf
        fabric64 = Fabric(cfg, 64)
        self.assertEqual(fabric64.slots, 64)
        route_inter = fabric64.route(0, 8)
        self.assertEqual(len(route_inter), 2)
        self.assertTrue(all(fabric64.links[e // 2][2] == "ib" for e in route_inter))

        # 128-GPU multi-leaf leaf-spine
        fabric128 = Fabric(cfg, 128)
        route_spine = fabric128.route(0, 64)
        self.assertEqual(len(route_spine), 4)
        self.assertTrue(all(fabric128.links[e // 2][2] == "ib" for e in route_spine))

        # Rail-parallel All-Reduce conservation for 8-GPU and 64-GPU
        for n_chips in (8, 64):
            fabric = fabric8 if n_chips == 8 else fabric64
            mapping = {r: r for r in range(n_chips)}
            tensor_bytes = 32768  # 8192 INT32 words
            event = dict(
                id="test.ar", kind="tp_all_reduce_sum", dtype="INT32",
                participants=list(range(n_chips)),
                logical_tensor_bytes=tensor_bytes,
                input_bytes_per_rank=tensor_bytes,
                int32_adds=(n_chips - 1) * (tensor_bytes // 4),
            )
            all_rounds = list(rounds(event, mapping, fabric.node_size, fabric))
            total_adds = sum(adds for r in all_rounds for _, _, _, adds in r)
            self.assertEqual(total_adds, event["int32_adds"])
            if n_chips == 8:
                # Direct NVSwitch RS + AG = 2 rounds
                self.assertEqual(len(all_rounds), 2)
            else:
                # 1 RS + 2*(8-1)=14 parallel IB ring rounds + 1 AG = 16 rounds
                self.assertEqual(len(all_rounds), 16)
                # Verify all 8 IB rails per server are active simultaneously in inter-node ring round 1
                first_ib_round = all_rounds[1]
                src_rails_node0 = {src % 8 for src, dst, _, _ in first_ib_round if src // 8 == 0 and dst // 8 != 0}
                self.assertEqual(src_rails_node0, set(range(8)))

    def test_llama_and_deepseek_system_replay_on_8_and_64_gpus(self):
        spec = load_hardware("h100")
        net = load_config("h100")
        for chips in (8, 64):
            # LLaMA3-70B backbone
            req_l = DecodeRequest.for_model("llama3_70b", batch=1, sequence_length=512, decode_steps=1)
            stages_l = high_compute_stages("llama3_70b", "h100", backbone=True, hbm_chips=chips)
            rep_l = run_llama_model(req_l, "h100", spec, stages=stages_l, backbone=True, auto_tile=True)
            fabric, slots, _ = place(rep_l, net)
            traffic = LinkTraffic(fabric, slots)
            observed_flights = {}
            def record(row):
                traffic.record(row)
                if row.get("action") == "hop":
                    medium = row["medium"]
                    observed_flights.setdefault(medium, row["finish_ns"] - row["start_ns"] - row["serialization_ns"])
            replay = Replay(rep_l, rep_l["communication_events"], fabric, slots).run(record, breakdown=True)
            self.assertAlmostEqual(observed_flights["nvlink"], 80.0, places=6)
            if chips == 64:
                self.assertAlmostEqual(observed_flights["ib"], 1000.0, places=6)
            cap = replay_capacity(rep_l, slots, fabric, rep_l["communication_events"], replay)
            counts = communication_counts(replay, False)
            energy = summarize_system_energy(rep_l, counts, traffic, cap["level"], replay["system_ns"])
            self.assertEqual(energy["status"], "available")
            self.assertGreater(replay["system_ns"], 0)
            self.assertTrue(math.isclose(sum(replay["critical_path_ns"].values()), replay["system_ns"]))

            # DeepSeek-R1 backbone
            req_d = DecodeRequest.for_model("deepseek_r1", batch=1, sequence_length=2048, decode_steps=1)
            stages_d = high_compute_stages("deepseek_r1", "h100", backbone=True, hbm_chips=chips)
            rep_d = run_deepseek_model(req_d, "h100", spec, stages=stages_d, backbone=True, auto_tile=True)
            fabric_d, slots_d, _ = place(rep_d, net)
            traffic_d = LinkTraffic(fabric_d, slots_d)
            replay_d = Replay(rep_d, rep_d["communication_events"], fabric_d, slots_d).run(traffic_d.record, breakdown=True)
            cap_d = replay_capacity(rep_d, slots_d, fabric_d, rep_d["communication_events"], replay_d)
            counts_d = communication_counts(replay_d, False)
            energy_d = summarize_system_energy(rep_d, counts_d, traffic_d, cap_d["level"], replay_d["system_ns"])
            self.assertEqual(energy_d["status"], "available")
            self.assertGreater(replay_d["system_ns"], 0)
            self.assertTrue(math.isclose(sum(replay_d["critical_path_ns"].values()), replay_d["system_ns"]))


if __name__ == "__main__":
    unittest.main()
