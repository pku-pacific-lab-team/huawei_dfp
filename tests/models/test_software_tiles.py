import unittest

from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.compute_path import compute_path_cycles, compute_path_report
from src.models.config import DecodeRequest
from src.models.decoder_kernels import DecoderKernels
from src.models.deepseek_model import _run_deepseek
from src.models.llama_block import RankOperators
from src.models.llama_model import _run_model
from tests.models.test_llama_model import TINY
from tests.models import test_deepseek_model as moe


class SoftwareTileTest(unittest.TestCase):
    def test_tpu_joint_gate_search_and_native_diagnostics(self):
        spec = load_hardware("tpu")
        kernels = DecoderKernels("tpu", spec, "timing")
        graph = RankOperators(kernels, 0)
        graph.u = kernels.units
        x = graph.tensor("x", (1, 8192), "INT8", [8192] * graph.u, "input")
        graph.matrix("gate", x, 28672)
        node = graph.execute(search_tiles=True)["nodes"][0]
        search = node["tile_search"]
        self.assertEqual(search["selected_requested"], (256, 256, 512))
        self.assertEqual(search["selected_cmem"]["cmem_mode"], "bypass")
        self.assertEqual(node["local_compute_cycles"], 361844)
        self.assertEqual(node["action_counts"]["cmem_read_bytes"]["count"], 0)
        self.assertEqual(node["private_memory"]["cmem"]["required_bytes"], 0)
        candidates = {c["requested"]: c for c in search["candidates"] if c["cmem"] == search["default_cmem"]}
        for requested, waves, waived, cycles in (((256, 128, 256), 3584, 3528, 690558),
                                                 ((256, 2048, 512), 112, 84, 528552),
                                                 ((256, 256, 512), 896, 868, 511810)):
            c = candidates[requested]
            self.assertEqual(c["cycles"], cycles)
            detail, = c["per_tensorcore_shape"]
            self.assertEqual(detail["cmem"]["mode"], "tiled")
            self.assertGreater(detail["cmem"]["allocated_bytes"], 0)
            self.assertEqual({k: v for k, v in detail.items() if k != "cmem"}, dict(shape=(1, 8192, 14336),
                             effective_mkn=[1, *requested[1:]], input_buffer_slots=2, matrix_waves=waves,
                             waived_k_boundaries=waived, fill_drain_service_cycles_saved=waived*254, cycles=cycles))

    def test_tpu_selects_small_cmem_panel_for_grouped_scores(self):
        kernels = DecoderKernels("tpu", load_hardware("tpu"), "timing")
        graph = RankOperators(kernels, 0)
        graph.u = kernels.units
        x = graph.tensor("x", (8, 128), "INT8", [1024] * graph.u, "input")
        graph.matrix("scores", x, 4097 * graph.u)
        node, = graph.execute(search_tiles=True)["nodes"]
        search = node["tile_search"]
        self.assertEqual(search["selected_cmem"], {"cmem_mode": "tiled", "cmem_groups_mn": (4, 1)})
        self.assertLess(node["local_compute_cycles"], min(t["cycles"] for t in search["candidates"]
                                                           if t["cmem"]["cmem_mode"] == "bypass"))
        self.assertGreater(node["action_counts"]["cmem_read_bytes"]["count"], 0)

    def test_tpu_deduplicates_after_vmem_fallback_across_uneven_shards(self):
        spec = load_hardware("tpu")
        spec.values["vmem_usable_bytes"] = 20000
        kernels = DecoderKernels("tpu", spec, "timing")
        graph = RankOperators(kernels, 0)
        graph.u = kernels.units
        x = graph.tensor("x", (1, 300), "INT8", [300] * graph.u, "input")
        graph.matrix("out", x, 601)
        trials = graph.execute(search_tiles=True)["nodes"][0]["tile_search"]["candidates"]
        signatures = set()
        for t in trials:
            details = t["per_tensorcore_shape"]
            self.assertEqual([d["shape"] for d in details], [(1, 300, 300), (1, 300, 301)])
            signatures.add(tuple((tuple(d["effective_mkn"]), d["cmem"]["mode"], tuple(d["cmem"]["outer_tile_mkn"]),
                                  d["cmem"]["buffer_slots"]) for d in details))
            self.assertEqual(t["cycles"], max(d["cycles"] for d in details))
        self.assertEqual(len(signatures), len(trials))
        self.assertLess(trials[0]["per_tensorcore_shape"][0]["effective_mkn"][2], 256)

    def test_shared_chip_serializes_while_remote_expert_overlaps(self):
        chips = [dict(chip_id=i, steps=[{"runs": {"work": str(i)}}]) for i in (0, 1)]
        schedule, profiles = [], {str(i): {"nodes": []} for i in (0, 1)}
        def op(name, deps, chip, cycles):
            profiles[str(chip)]["nodes"].append(dict(id=name, local_compute_cycles=cycles))
            schedule.append(dict(id=f"step.0/{name}", depends_on=deps, profile_node=name,
                                 invocation="work", chips=[chip]))
            return schedule[-1]["id"]

        root = op("router", [], 0, 2)
        a = op("expert.a", [root], 0, 10)
        b = op("expert.b", [root], 0, 3)
        c = op("expert.c", [root], 1, 18)
        combined = op("combine", [a, b, c], 0, 2)
        schedule.append(dict(id="model.logits", depends_on=[combined], chips=[0]))
        self.assertEqual(compute_path_cycles(schedule, [], chips, [], profiles), 2 + max(10 + 3, 18) + 2)
        path = compute_path_report(schedule, [], chips, [], profiles, 2e9)
        self.assertEqual([n["schedule_node"] for n in path["critical_path"]], [root, c, combined])
        self.assertEqual(path["critical_path_seconds"], 22 / 2e9)

        # The second local expert also waits for the first expert's use of the chip.
        profiles["1"]["nodes"][0]["local_compute_cycles"] = 8
        path = compute_path_report(schedule, [], chips, [], profiles, 2e9)
        self.assertEqual([n["schedule_node"] for n in path["critical_path"]], [root, a, b, combined])
        self.assertEqual([n["cycles"] for n in path["critical_path"]], [2, 10, 3, 2])

    def test_pp_delivery_by_source_and_tp_barrier(self):
        chips = [dict(chip_id=i, steps=[{"block": str(i)}]) for i in range(4)]
        stages = [{"chips": [0, 1]}, {"chips": [2, 3]}]
        profiles = {str(i): {"nodes": [dict(id="op", local_compute_cycles=n),
                                       dict(id="sync", local_compute_cycles=0)]}
                    for i, n in enumerate((9, 1, 1, 9))}
        left = dict(id="step.0/left", depends_on=[], stage=0, profile_slot="block", profile_node="op")
        sync = dict(id="step.0/sync", depends_on=[left["id"]], stage=0, profile_slot="block", profile_node="sync")
        pp = dict(id="step.0/pp", depends_on=[sync["id"]])
        right = dict(id="step.0/right", depends_on=[pp["id"]], stage=1, profile_slot="block", profile_node="op")
        gather = dict(id="step.0/gather", depends_on=[right["id"]], stage=1, profile_slot="block", profile_node="sync")
        schedule = [left, sync, pp, right, gather, dict(id="model.logits", depends_on=[gather["id"]], owner_chip=2)]
        events = [dict(id=pp["id"], deliveries=[dict(source=0, destination=2), dict(source=1, destination=3)]),
                  dict(id=gather["id"], kind="tp_gather", destinations=[2])]
        self.assertEqual(compute_path_cycles(schedule, events, chips, stages, profiles), 10)
        events.append(dict(id=sync["id"], kind="tp_all_reduce_sum"))
        self.assertEqual(compute_path_cycles(schedule, events, chips, stages, profiles), 18)
        path = compute_path_report(schedule, events, chips, stages, profiles, None)
        self.assertEqual([(n["schedule_node"], n["chip_id"]) for n in path["critical_path"]],
                         [(left["id"], 0), (right["id"], 3)])
        self.assertIsNone(path["critical_path_seconds"])

    def test_default_tie_and_timing_requirement(self):
        stages = [dict(layers=[0, 3], chips=[0])]
        args = TINY, DecodeRequest(1, 3, 1), "tsp_cim", load_hardware("tsp_cim"), stages
        report = _run_model(*args, "timing", auto_tile=True)
        search = report["tile_search"]
        self.assertEqual(search["selected_policy"], "default")
        self.assertEqual(search["saved_cycles"], 0)
        self.assertEqual(search["baseline"], search["selected"])
        self.assertEqual(report["chips"][0]["steps"][0]["local_compute_cycles"], search["selected"]["critical_path_cycles"])
        self.assertEqual(report["critical_path_seconds"], search["selected"]["critical_path_seconds"])
        with self.assertRaisesRegex(ValueError, "requires timing"):
            _run_model(*args, "count", auto_tile=True)

    def test_tsp_weight_buffer_peak_excludes_cumulative_installs(self):
        spec = load_hardware("tsp")
        for mode in ("count", "timing"):
            kernels = DecoderKernels("tsp", spec, mode)
            for k in (320, 640):
                cost = kernels.resolve(kernels.kernel("gemm", 1, k, 320))
                buf = cost.private["weight_buffer"]
                self.assertEqual(buf["required_bytes"], 320 * 320)
                self.assertEqual(buf["capacity_bytes"], spec.values["weight_buffer_bytes"])
                self.assertEqual(cost.actions["mem_read_weight_bytes"]["count"], k * 320)
                self.assertEqual(cost.actions["weight_install_bytes"]["count"], 0)

    def test_smaller_gemm_when_default_weight_buffer_overflows(self):
        config = dict(TINY, num_hidden_layers=1, hidden_size=320, intermediate_size=1280, vocab_size=1280)
        stages = [dict(layers=[0, 1], chips=[0])]
        spec = load_hardware("tsp")
        spec.values["weight_buffer_bytes"] = 320 * 320
        args = config, DecodeRequest(1, 3, 1), "tsp", spec, stages, "timing"
        with self.assertRaises(BlockCapacityError):
            _run_model(*args)
        report = _run_model(*args, auto_tile=True)
        search = report["tile_search"]
        self.assertEqual(search["baseline"]["capacity_error"]["level"], "weight_buffer")
        self.assertIsNone(search["latency_reduction_fraction"])
        self.assertEqual(search["selected_policy"], "per_node")
        self.assertEqual(report["critical_path_seconds"], search["selected"]["critical_path_seconds"])
        self.assertEqual(sum(n["cycles"] for n in report["critical_path"]), search["selected"]["critical_path_cycles"])
        spec.values["weight_buffer_bytes"] = 1
        with self.assertRaises(BlockCapacityError):
            _run_model(*args, auto_tile=True)

    def test_custom_moe_routes_and_expert_tensor_parallelism(self):
        args = moe.C, moe.REQUEST, "tpu", load_hardware("tpu"), moe.PLAN, moe.ROUTES, "timing"
        baseline = _run_deepseek(*args)
        tuned = _run_deepseek(*args, auto_tile=True)
        self.assertEqual(baseline["routing"], tuned["routing"])
        self.assertEqual(baseline["communication_events"], tuned["communication_events"])
        self.assertEqual(baseline["step_totals"], tuned["step_totals"])
        def replay(r):
            return compute_path_cycles(r["schedule"], r["communication_events"], r["chips"], r["stages"], r["profiles"])
        search = tuned["tile_search"]
        self.assertEqual(replay(baseline), search["baseline"]["critical_path_cycles"])
        self.assertEqual(replay(tuned), search["selected"]["critical_path_cycles"])
        self.assertLessEqual(replay(tuned), replay(baseline))

    def test_larger_vector_rejected_with_other_resident_tensors(self):
        kernels = DecoderKernels("tsp", load_hardware("tsp"), "timing")
        g = RankOperators(kernels, 0)
        g.u = kernels.units
        inputs = [g.tensor(t, (8192,), "INT32", [16384] * 2, "input") for t in ("gate", "up")]
        g.element("act", inputs, "INT8", "swiglu")
        default = g.execute()
        g.reserved = [kernels.capacity - n for n in default["capacity"]["unit_peak_bytes"]]
        tuned = g.execute(search_tiles=True)
        record = tuned["nodes"][0]["tile_search"]
        large = next(c for c in record["candidates"] if c["requested"] == 2048)
        self.assertIn("capacity_error", large)
        self.assertGreater(large["capacity_error"]["required_bytes"], kernels.capacity)
        self.assertLessEqual(max(tuned["capacity"]["unit_peak_bytes"]), kernels.capacity)
