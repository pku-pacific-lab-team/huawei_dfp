import tempfile
import unittest
from pathlib import Path

from scripts.verify_issue4 import invoke
from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model


class BackboneTest(unittest.TestCase):
    def test_cli_boundaries_placement_and_accounting(self):
        cases = [
            ("tsp", "llama3_70b", range(64), 256, 64, 131072),
            ("tpu", "llama3_70b", range(64), 2, 2, 131072),
            ("ascend", "deepseek_r1", range(30, 34), 2, 2, 2304),
            ("tsp_cim", "deepseek_r1", range(30, 34), 256, 4, 2304),
        ]
        for arch, model, layers, chips, pp, kv_bytes in cases:
            with self.subTest(arch=arch, model=model), tempfile.TemporaryDirectory() as folder:
                report, net = invoke(arch, model, Path(folder) / "result.json", "timing", "--backbone")
                self.assertEqual((report["model_scope"], net["model_scope"]), ("backbone", "backbone"))
                self.assertEqual(len(report["chips"]), chips)
                self.assertEqual(len(report["stages"]), pp)
                self.assertEqual([i for stage in report["stages"] for i in range(*stage["layers"])], list(layers))
                if model == "deepseek_r1" and chips == 256:
                    for i, stage in enumerate(report["stages"]):
                        ids = list(range(i * 64, (i + 1) * 64))
                        self.assertEqual(stage["chips"], ids)
                        self.assertEqual(stage["attention_chips"], ids[:16])
                        pairs = [ids[j:j + 2] for j in range(0, 16, 2)]
                        self.assertEqual(stage["expert_groups"], pairs + [[cid] for cid in ids[16:]])
                        self.assertEqual(stage["expert_owners"][:16], [j // 2 for j in range(16)])
                        self.assertEqual(stage["expert_owners"][16:], [8 + j // 5 for j in range(240)])
                        self.assertEqual(stage["shared_group"], 0)
                nodes = {n["id"]: n for n in report["schedule"]}
                self.assertEqual(list(nodes)[0], "step.0/hidden_input")
                self.assertEqual(list(nodes)[-1], "model.hidden")
                self.assertEqual(nodes["model.hidden"]["shape"], nodes["step.0/hidden_input"]["shape"])
                self.assertEqual(len(nodes["step.1/hidden_input"]["depends_on"]), 1)
                self.assertTrue(all("/head/" not in n and "/embedding/" not in n for n in nodes))
                for chip in report["chips"]:
                    resident = chip["resident_bytes_per_unit"]
                    self.assertTrue(all("embedding" not in k and "head" not in k for k in resident))
                events = [e["kind"] for e in net["events"]]
                self.assertTrue(set(events).isdisjoint({"decode_feedback", "token_distribution", "tp_gather"}))
                self.assertEqual(events.count("pp_activation"), 2 * (pp - 1))
                for i, totals in enumerate(report["step_totals"]):
                    self.assertEqual(totals["logical_kv_append_bytes"], kv_bytes)
                    self.assertEqual(totals["executed_useful_macs"],
                                     sum(c["steps"][i]["useful_macs"] for c in report["chips"]))
                    if model == "deepseek_r1":
                        self.assertEqual(totals["routed_assignments"], 32)
                        self.assertEqual(totals["shared_expert_tokens"], 4)
                        self.assertEqual(totals["physical_kv_append_bytes"], 36864 if chips == 256 else 2304)
                        self.assertEqual(report["chips"][0]["resident_routed_experts_per_layer"],
                                         2 if chips == 256 else 256)
                self.assertGreater(report["critical_path_cycles"], 0)

    def test_r1_plan_routing_and_capacity_use_the_selected_layers(self):
        request = DecodeRequest.for_model("deepseek_r1", 1, None, 2)
        spec = load_hardware("tpu")
        def run(**opts):
            return run_deepseek_model(request, "tpu", spec, mode="count", backbone=True, **opts)

        route = dict(assignments=[list(range(8))], overrides=[dict(step=1, layer=33, assignments=[list(range(8, 16))])])
        plan = [dict(layers=[30, 32], chips=[9]), dict(layers=[32, 34], chips=[4])]
        report = run(routing=route, stages=plan)
        self.assertEqual(report["routing"]["step.1/layer.33"]["assignments"], [list(range(8, 16))])
        with self.assertRaises(ValueError):
            run(stages=[dict(layers=[30, 33], chips=[0])])
        with self.assertRaises(ValueError):
            run(stages=[dict(layers=[0, 3], chips=[0])])
        route["overrides"][0]["layer"] = 29
        with self.assertRaises(ValueError):
            run(routing=route)
        with self.assertRaises(BlockCapacityError):
            run(pp=1)
