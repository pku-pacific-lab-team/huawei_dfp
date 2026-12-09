import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.models.chip import load_hardware
from src.models.block_graph import BlockCapacityError
from src.models.config import DecodeRequest, load_model
from src.models.grouped_attention import head_waves, row_waves
from src.models.llama_block import _run_block, run_llama_block
from src.models.resident_attention import hemisphere_jobs


ROOT = Path(__file__).resolve().parents[2]
TINY = {**load_model("llama3_70b"), "hidden_size": 32, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 48}


def nodes(step):
    return {node["id"]: node for node in step["nodes"]}


class LlamaBlockTest(unittest.TestCase):
    def test_batch_two_preserves_kv_append_and_matrix_work(self):
        for arch in ("ascend", "tpu", "tsp", "cim_tsp"):
            report = _run_block(TINY, DecodeRequest(2, 6, 1), arch, load_hardware(arch), 2, 0, "count")
            self.assertEqual(report["step_totals"][0]["logical_kv_append_bytes"], 2*2*2*8)
            for steps in report["profiles"].values():
                self.assertEqual(nodes(steps[0])["kv.append"]["appended_bytes"], 2*2*8)

    def test_resident_jobs_keep_paired_kv_local_and_share_only_the_tail(self):
        lanes = hemisphere_jobs((1, 7, 2))
        self.assertEqual(lanes, [
            [(0, 0, 1, False), (2, 8, 2, True)],
            [(1, 1, 7, False), (2, 8, 2, True)],
        ])

    def test_resident_kv_append_and_transfers_match_the_physical_shards(self):
        # Two private KV groups plus an unpaired group. An odd query-row count
        # also splits the last softmax row. Verify both append parities.
        config = dict(TINY, hidden_size=24, num_attention_heads=3, num_key_value_heads=3)
        for arch in ("tsp", "cim_tsp"):
            r = _run_block(config, DecodeRequest(1, 2, 2), arch, load_hardware(arch), 1, 0, "timing")
            for length, step in zip((3,4), next(iter(r["profiles"].values())), strict=True):
                ops = nodes(step)
                for key in ("key.cache", "value.cache"):
                    self.assertEqual(step["tensors"][key]["owners_per_local_kv_head"], [[0], [1], [0,1]])
                append = ops["kv.append"]
                self.assertEqual(append["appended_bytes"], 2*3*8)
                expected = [2*8+4]*2  # Owned K + V and half of the final V.
                expected[(length-1)%2] += 8
                self.assertEqual(list(map(sum, zip(*append["routed_bytes"]))), expected)
                for key in ("qk.grouped", "pv"):
                    self.assertEqual(ops[key]["useful_macs"], 3*8*length)
                    self.assertEqual(ops[key]["cache_read_payload_bytes"], 3*8*length)
                    self.assertEqual(ops[key]["local_gemm_calls_per_unit"], [2, 2])
                soft = ops["softmax"]["action_counts"]
                self.assertEqual(soft["fp32_exp"]["count"], 3*length)
                self.assertEqual(soft["fp32_max"]["count"], 3*(length-1))
                self.assertEqual(soft["fp32_add"]["count"], 3*(length-1))
                self.assertEqual(soft["fp32_rcp"]["count"], 3)
                middle = sum((t%2 == 0) != (t < (length+1)//2) for t in range(length))
                self.assertEqual(ops["scores.unpack"]["peer_payload_bytes"], 4*middle)
                for key in ("kv.append", "query.pack", "scores.unpack", "probabilities.pack", "context.unpack"):
                    op = ops[key]
                    counts = op["action_counts"]
                    for direction, stream in (("read","input_stream_bytes"), ("write","output_stream_bytes")):
                        self.assertEqual(counts["mem_"+direction+"_bytes"]["count"], op[direction+"_bytes"])
                        self.assertGreaterEqual(counts[stream]["count"], op[direction+"_bytes"])
                    self.assertTrue(set(op["inputs"]+op["outputs"]).issubset(op["live_tensors"]))
                    self.assertGreater(op["local_compute_cycles"], 0)

    def test_disjoint_attention_tiles_cover_all_local_query_heads(self):
        groups = (1, 7, 2)
        kv_for_head = [kv for kv, count in enumerate(groups) for _ in range(count)]
        for units, alignment in ((32, 16), (2, 1)):
            for n in (2, 16, 33):
                cells = set()
                waves = list(head_waves(groups, n, units, alignment))
                for wave_number, wave in enumerate(waves):
                    start = wave_number * units
                    active = range(start, min(start + units, len(groups)))
                    self.assertEqual({tile.kv for tile in wave}, set(active))
                    available = sum(groups[kv] * ((n+alignment-1)//alignment) for kv in active)
                    self.assertEqual(len(wave), min(available, units))
                    for tile in wave:
                        self.assertEqual(tile.col % alignment, 0)
                        for head in range(tile.head, tile.head+tile.m):
                            self.assertEqual(kv_for_head[head], tile.kv)
                            cells.update((head, col) for col in range(tile.col, tile.col+tile.n))
                expected = {(h, col) for h in range(sum(groups)) for col in range(n)}
                self.assertEqual(cells, expected)
                self.assertEqual(sum(t.m*t.n for wave in waves for t in wave), len(cells))

    def test_row_waves_fill_lanes_without_mixing_softmax_rows(self):
        for rows, length, units in ((5, 7, 32), (2, 3, 32), (5, 17, 2), (64, 33, 32)):
            plan = list(row_waves(rows, length, units))
            self.assertEqual(sum(len(parts)*repeat for parts, repeat in plan), rows)
            for parts, _ in plan:
                self.assertEqual(sum(map(len, parts)), min(units, len(parts)*length))
                self.assertTrue(all(sum(row) == length and min(row) > 0 for row in parts))

    def test_ascend_multiple_group_waves_reuse_cores(self):
        config = dict(TINY, hidden_size=68, num_attention_heads=34, num_key_value_heads=34)
        report = _run_block(config, DecodeRequest(1, 2, 1), "ascend", load_hardware("ascend"), 1, 0, "timing")
        step = next(iter(report["profiles"].values()))[0]
        for name in ("qk.grouped", "pv"):
            node = nodes(step)[name]
            self.assertEqual([(p["active_units"], p["repetitions"]) for p in node["phases"]], [(32, 1), (2, 1)])
            self.assertEqual(node["local_compute_cycles"], sum(p["repetitions"]*p["cycles_per_wave"] for p in node["phases"]))
            self.assertEqual(node["useful_macs"], 34*3*2)
        cache = step["tensors"]["key.cache"]
        self.assertEqual(cache["unit_per_local_kv_head"], [*range(32), 0, 1])
        self.assertEqual(cache["bytes_per_unit"], [2*32*16]*2 + [32*16]*30)

    def test_tiny_two_steps_shapes_dependencies_and_reductions(self):
        request = DecodeRequest(1, 2, 2)
        report = _run_block(TINY, request, "tpu", load_hardware("tpu"), 2, 0, "timing")
        for length, step in zip((3, 4), next(iter(report["profiles"].values()))):
            n = nodes(step)
            t = step["tensors"]
            self.assertEqual(t["output"]["shape"], [1, 32])
            self.assertEqual(n["attention.residual"]["inputs"], ["input", "attention.reduce.to_int8"])
            self.assertEqual(n["output"]["inputs"], ["attention.residual", "ffn.reduce.to_int8"])
            for prefix, projection in (("attention", "attention.output.partial"), ("ffn", "ffn.down.partial")):
                reduce = prefix+".reduce"
                self.assertEqual(t[projection]["dtype"], "INT32")
                self.assertEqual(n[reduce]["depends_on"], [projection])
                self.assertEqual(n[reduce+".to_int8"]["depends_on"], [reduce])
                self.assertEqual(n[reduce]["payload_bytes_per_rank"], 32*4)
                self.assertEqual(n[reduce]["group_int32_adds"], 32)
                self.assertIsNone(n[reduce]["communication_cycles"])
            self.assertEqual(n["ffn.swiglu"]["depends_on"], ["ffn.gate", "ffn.up"])
            self.assertEqual(t["ffn.up.weight"]["shape"], [32,24])
            up = n["ffn.up"]
            self.assertEqual(up["useful_macs"], 32 * 24)
            self.assertEqual(up["action_counts"]["matrix_mac"]["count"], 2 * 128 * 32 * 128)
            self.assertEqual(up["action_counts"]["matrix_mac"]["basis"], "padded")
            self.assertEqual(t["ffn.down.partial.weight"]["shape"], [24,32])
            self.assertEqual(n["kv.append"]["token_interval"], [length-1, length])
            self.assertEqual(n["kv.append"]["updates"], ["key.cache","value.cache"])
            self.assertEqual(n["kv.append"]["appended_bytes"], 16)
            for key in ("pv","qk.grouped"):
                self.assertIn("kv.append", n[key]["depends_on"])
                self.assertEqual(n[key]["cache_read_payload_bytes"], length*8)
                self.assertEqual([(p["active_units"], p["repetitions"]) for p in n[key]["phases"]], [(2, 1)])
            self.assertNotIn("qk.sum", n)
            self.assertEqual(n["softmax"]["row_waves"], [([[length], [length]], 1)])
            self.assertEqual(t["probabilities"]["bytes_per_unit"], [length] * 2)
            for name in ("query.pack", "scores.unpack", "probabilities.pack", "context.unpack"):
                transfer = n[name]
                for direction in ("read", "write"):
                    self.assertEqual(transfer["action_counts"]["hbm_"+direction+"_bytes"]["count"],
                                     transfer[direction+"_bytes"])
                vmem = transfer["private_memory"]["vmem"]
                self.assertTrue(0 < vmem["required_bytes"] <= vmem["capacity_bytes"])
            for name in ("attention_norm","ffn_norm"):
                a = n[name]["action_counts"]
                self.assertEqual(a["fp32_add"]["count"], 32)
                self.assertEqual(a["fp32_mul"]["count"], 3*32+1)
                self.assertEqual(a["fp32_rsqrt"]["count"], 1)
                self.assertEqual(n[name]["normalizer_multiplier"], 1/32)
            soft = n["softmax"]["action_counts"]
            for op in ("fp32_add","fp32_max"):
                self.assertEqual(soft[op]["count"], 2*(length-1))
            self.assertEqual(soft["fp32_exp"]["count"], 2*length)
            self.assertEqual(soft["fp32_rcp"]["count"], 2)
            mac = (32*(16+8+8) + 16*32 + 3*32*24 + 2*16*length)
            self.assertEqual(step["useful_macs"], mac)
            self.assertEqual(step["local_compute_cycles"], sum(row["local_compute_cycles"] for row in n.values()))

    def test_kv_replication_and_uneven_head_groups(self):
        for tp in (1, 3, 4):
            with self.subTest(tp=tp):
                r = _run_block(TINY, DecodeRequest(1, 6, 1), "tpu", load_hardware("tpu"), tp, 0, "count")
                pairs = [(q, kv) for c in r["chips"] for q,kv in zip(range(*c["query_heads"]), c["query_to_kv"])]
                self.assertEqual(pairs, [(0,0),(1,0),(2,1),(3,1)])
                heads = sum(c["kv_heads"][1]-c["kv_heads"][0] for c in r["chips"])
                self.assertEqual(heads, {1:2, 3:3, 4:4}[tp])
                total = r["step_totals"][0]
                self.assertEqual(total["physical_kv_append_bytes"], heads*8*2)
                self.assertEqual(total["replica_projection_macs"], 2*32*8*(heads-2))
                filled = 0
                for chip in r["chips"]:
                    step = r["profiles"][chip["profile"]][0]
                    filled += sum(step["tensors"][t]["logical_bytes"] for t in ("key.cache","value.cache"))
                    self.assertIsNone(step["local_compute_cycles"])
                self.assertEqual(filled, heads*2*8*7)

    def test_exact_and_one_byte_short_chip_capacity(self):
        request = DecodeRequest(1, 3, 1)
        for arch in ("ascend", "tpu"):
            with self.subTest(arch=arch):
                spec = load_hardware(arch)
                capacity = spec.chip if arch == "ascend" else spec.values
                def run():
                    report = _run_block(TINY, request, arch, spec, 2, 0, "count")
                    return next(iter(report["profiles"].values()))[0]
                step = run()
                peak = step["capacity"]["peak"]["required_bytes"]
                capacity["hbm_usable_bytes"] = peak
                self.assertEqual(run()["capacity"]["peak"]["required_bytes"], peak)
                capacity["hbm_usable_bytes"] -= 1
                with self.assertRaises(BlockCapacityError) as raised:
                    run()
                diagnostic = raised.exception.to_dict()
                self.assertEqual((diagnostic["required_bytes"], diagnostic["capacity_bytes"]), (peak, peak-1))
                self.assertEqual(sum(diagnostic["tensors"].values()), peak)
                self.assertEqual((diagnostic["level"], diagnostic["chip"]), ("HBM", 0))
                self.assertIn("key.cache", diagnostic["tensors"])
                self.assertIn("ffn.down.partial.weight", diagnostic["tensors"])
                self.assertNotIn("input", nodes(step)["ffn.swiglu"]["live_tensors"])

    def test_real_half_capacity_fails_before_simulation(self):
        with patch("src.models.decoder_kernels.simulate_gemm", side_effect=AssertionError("ran GEMM")):
            with self.assertRaises(BlockCapacityError) as raised:
                run_llama_block(DecodeRequest(1,127,2), "tsp", load_hardware("tsp"), tp=2)
        self.assertEqual(raised.exception.level, "MEM")
        self.assertIn(raised.exception.unit, (0,1))

    def test_private_workspaces_and_resident_tile_fallback(self):
        for arch in ("ascend", "tpu"):
            spec = load_hardware(arch)
            if arch == "ascend":
                spec.capacities["L0A"] = 511
                expected = ("L0A", 512, 511)
            else:
                spec.values["vmem_usable_bytes"] = 35
                expected = ("vmem", 36, 35)  # 12 stored and 24 FP32 scratch bytes per RoPE pair.
            with self.subTest(arch=arch), self.assertRaises(BlockCapacityError) as raised:
                _run_block(TINY, DecodeRequest(1,3,1), arch, spec, 2, 0, "count")
            error = raised.exception
            self.assertEqual((error.level, error.required_bytes, error.capacity_bytes), expected)
        request = DecodeRequest(1,127,2)
        spec = load_hardware("tsp")
        def ffn_stage():
            result = run_llama_block(request, "tsp", spec)
            return nodes(next(iter(result["profiles"].values()))[0])["ffn.swiglu"]
        original = ffn_stage()
        spec.mem_total_bytes = original["required_bytes"] - spec.mem_n_slices
        fitted = ffn_stage()
        self.assertLessEqual(fitted["required_bytes"], spec.mem_total_bytes)
        self.assertLess(sum(fitted["scratch_per_unit"]), sum(original["scratch_per_unit"]))

    def test_four_real_rank_shards_count_and_timing(self):
        request = DecodeRequest(1,127,2)
        for arch in ("ascend", "tpu", "tsp", "cim_tsp"):
            with self.subTest(arch=arch):
                spec = load_hardware(arch)
                previous = run_llama_block(request, arch, spec, mode="count")
                timed = run_llama_block(request, arch, spec, mode="timing")
                self.assertEqual(timed["chips"][1]["query_heads"], [16,32])
                self.assertEqual(timed["chips"][1]["kv_heads"], [2,4])
                for a,b in zip(next(iter(previous["profiles"].values())), next(iter(timed["profiles"].values()))):
                    self.assertEqual(a["useful_macs"], b["useful_macs"])
                    self.assertGreater(b["local_compute_cycles"], 0)
                    self.assertEqual([n["action_counts"] for n in a["nodes"]], [n["action_counts"] for n in b["nodes"]])
                    self.assertEqual(a["capacity"], b["capacity"])
                    self.assertEqual(nodes(b)["kv.append"]["appended_bytes"], 512)
                    self.assertEqual(b["tensors"]["key.cache"]["shape"], [1,2,129,128])
                self.assertEqual([t["logical_useful_macs"] for t in timed["step_totals"]], [857735168,857751552])

    def test_cli_diagnostic_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "block.json"
            cmd = [sys.executable, str(ROOT/"scripts/run_llama_block.py"), "--architecture", "tsp",
                   "--mode", "count", "--output", str(target)]
            subprocess.run(cmd, cwd=tmp, capture_output=True, check=True)
            content = target.read_bytes()
            self.assertEqual(json.loads(content)["kind"], "llama_decoder_block")
            failed = subprocess.run([*cmd, "--tp", "2"], cwd=tmp, capture_output=True)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(json.loads(failed.stderr)["status"], "insufficient_capacity")
            self.assertEqual(target.read_bytes(), content)
