import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.verify_issue4 import invoke
from src.models.block_graph import BlockCapacityError
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model


class BackboneTest(unittest.TestCase):
    def test_cli_boundaries_placement_and_accounting(self):
        cases = [
            ("tsp", "llama3_70b", range(80), 320, 80, 163840),
            ("tpu", "llama3_70b", range(80), 3, 3, 163840),
            ("ascend", "deepseek_r1", range(30, 34), 2, 2, 2304),
            ("tsp_cim", "deepseek_r1", range(30, 34), 216, 4, 2304),
        ]
        for arch, model, layers, chips, pp, kv_bytes in cases:
            with self.subTest(arch=arch, model=model), tempfile.TemporaryDirectory() as folder:
                report, net = invoke(arch, model, Path(folder) / "result.json", "timing", "--backbone")
                self.assertEqual((report["model_scope"], net["model_scope"]), ("backbone", "backbone"))
                self.assertEqual(len(report["chips"]), chips)
                self.assertEqual(len(report["stages"]), pp)
                self.assertEqual([i for stage in report["stages"] for i in range(*stage["layers"])], list(layers))
                tsp_moe = model == "deepseek_r1" and arch in ("tsp", "tsp_cim")
                if tsp_moe:
                    for i, stage in enumerate(report["stages"]):
                        ids = list(range(i * 54, (i + 1) * 54))
                        self.assertEqual(stage["chips"], ids)
                        self.assertEqual(stage["attention_chips"], ids[:4])
                        groups = stage["expert_groups"]
                        self.assertEqual([len(g) for g in groups], [16, 8, 8, 8, 8, 1, 1])
                        self.assertEqual([rank for g in groups for rank in g], ids[4:])
                        self.assertEqual(Counter(stage["expert_owners"]), dict(enumerate([83, 41, 41, 41, 41, 5, 4])))
                        self.assertEqual(stage["shared_group"], 6)
                        load = report["routing"][f"step.0/layer.{30+i}"]["assignments_per_group"].copy()
                        load[stage["shared_group"]] += 1
                        self.assertEqual(load, [1, 1, 2, 1, 2, 0, 2])
                nodes = {n["id"]: n for n in report["schedule"]}
                self.assertEqual(list(nodes)[0], "step.0/hidden_input")
                self.assertEqual(list(nodes)[-1], "model.hidden")
                self.assertEqual(nodes["model.hidden"]["shape"], nodes["step.0/hidden_input"]["shape"])
                if model == "llama3_70b":
                    self.assertEqual(nodes["model.hidden"]["depends_on"], ["step.1/layer.79/output"])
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
                        self.assertEqual(totals["physical_kv_append_bytes"], 9216 if tsp_moe else 2304)
                        if tsp_moe:
                            self.assertNotIn("expert_group", report["chips"][0])
                        else:
                            self.assertEqual(report["chips"][0]["resident_routed_experts_per_layer"], 256)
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
