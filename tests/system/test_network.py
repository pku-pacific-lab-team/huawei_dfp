import unittest

from src.system.collectives import rounds
from src.models.config import load_model
from src.models.deepseek_placement import compact_tsp_stages, recommended_stages
from src.system.placement import compact_full_stages, place
from src.system.topology import Fabric, load_config
from src.system.spread import scenario_design, scenario_routing


class NetworkTests(unittest.TestCase):
    def test_ici_small_slice(self):
        cfg = load_config("tpu")
        fabric = Fabric(cfg,31)
        self.assertEqual(fabric.shape,[2,4,4])
        self.assertTrue(all(len(fabric.route(a,b)) == 1 for a,b in zip(fabric.order,fabric.order[1:])))
        self.assertAlmostEqual(8192/cfg["bandwidth"]["ici"]["value"],163.84)
        cube = Fabric(cfg,64)
        self.assertTrue(all(len(cube.adj[i]) == 6 for i in range(64)))
        with self.assertRaisesRegex(ValueError, "one pod"):
            Fabric(cfg, 4097)

    def test_ascend_server_crossings(self):
        fabric = Fabric(load_config("ascend"),31)
        kinds = [tuple(fabric.links[e//2][2] for e in fabric.route(i,i+1)) for i in range(30)]
        self.assertEqual(kinds.count(("hccs",)),23)
        self.assertEqual(kinds.count(("pcie",)),4)
        self.assertEqual(kinds.count(("roce","roce")),3)
        self.assertEqual(fabric.links[fabric.route(0,5)[0]//2][3], fabric.links[fabric.route(6,1)[0]//2][3])

    def test_ports_and_identical_dragonfly(self):
        fabric = Fabric(load_config("tsp"),320)
        self.assertEqual(fabric.slots,360)
        self.assertEqual(len(fabric.ports),2*len(fabric.links))
        self.assertEqual(len(fabric.spares),40)
        self.assertEqual(len([b for b,_ in fabric.adj[0] if b==1]),3)
        self.assertFalse(set(fabric.order) & fabric.spares)
        self.assertTrue(all(len(fabric.adj[c]) <= 11 for c in range(fabric.slots)))
        self.assertEqual(fabric.describe()["topology_hash"],Fabric(load_config("tsp_cim"),320).describe()["topology_hash"])
        with self.assertRaisesRegex(ValueError,"Duplicate physical port"):
            fabric._connect(0,1,"local",ports=(0,0))
        cfg = load_config("tsp")
        cfg["layout"]["external_ports"] = 1
        with self.assertRaisesRegex(ValueError,"port budget"):
            Fabric(cfg,216)

    def test_min_chips_backbone_reuses_full_experts_slots_and_fabric(self):
        def report(scope, stages):
            return dict(model="deepseek_r1", model_scope=scope, stages=stages,
                        chips=[dict(chip_id=c) for stage in stages for c in stage["chips"]])
        cfg = load_config("tsp")
        full = compact_full_stages("deepseek_r1", "tsp")
        backbone = compact_tsp_stages(load_model("deepseek_r1"), backbone=True)
        r = report("backbone", backbone)
        _, mapping, counts = place(r, cfg, chip_budget=216)
        _, full_map, full_counts = place(report("full", full), cfg)
        self.assertEqual(full_counts["active_chips"], 3173)
        self.assertEqual((counts["active_chips"], counts["allocated_slots"], counts["installed_slots"]),
                         (216, 224, 3600))
        self.assertEqual(counts["topology_hash"], full_counts["topology_hash"])
        self.assertEqual(list(mapping.values()), [n+8*(n//64) for n in range(1490,1706)])
        for sampled in backbone:
            target = full[sampled["layers"][0]]
            self.assertEqual(sampled["expert_owners"], target["expert_owners"])
            self.assertEqual(sampled["shared_group"], target["shared_group"])
            for local, remote in zip([sampled["attention_chips"], *sampled["expert_groups"]],
                                     [target["attention_chips"], *target["expert_groups"]], strict=True):
                self.assertEqual([mapping[c] for c in local], [full_map[c] for c in remote])
        self.assertEqual(place(r, cfg, override=mapping)[2], counts)
        with self.assertRaisesRegex(ValueError,"budget"):
            place(r,cfg,chip_budget=215)
        with self.assertRaisesRegex(ValueError,"distinct"):
            place(r,cfg,dict.fromkeys(mapping,0))

    def test_four_layer_default_uses_eight_nodes_per_layer(self):
        stages = recommended_stages(load_model("deepseek_r1"), "tsp", backbone=True)
        report = dict(model="deepseek_r1", model_scope="backbone", stages=stages,
                      chips=[dict(chip_id=c) for stage in stages for c in stage["chips"]])
        for arch in ("tsp", "tsp_cim"):
            fabric, slots, counts = place(report, load_config(arch), chip_budget=256)
            self.assertEqual((counts["active_chips"], counts["allocated_groups"], fabric.slots),
                             (256, 32, 288))
            for i, stage in enumerate(stages):
                nodes = [stage["attention_chips"], *stage["expert_groups"]]
                self.assertEqual([[slots[c] for c in group] for group in nodes],
                                 [list(range(i*72+j*8, i*72+(j+1)*8)) for j in range(8)])
            self.assertEqual(place(report, load_config(arch), override=slots)[2], counts)
            with self.assertRaisesRegex(ValueError, "budget"):
                place(report, load_config(arch), chip_budget=255)

    def test_paired_scenarios_supply_one_topk_row_per_token(self):
        stages = recommended_stages(load_model("deepseek_r1"), "tsp", backbone=True)
        config = load_config("tsp")
        report = dict(model="deepseek_r1", model_scope="backbone", stages=stages,
                      chips=[dict(chip_id=c) for stage in stages for c in stage["chips"]],
                      request={"batch": 1, "decode_steps": 2})
        _, slots, _ = place(report, config)
        single = scenario_design(report, config, slots)
        report["request"]["batch"] = 4
        batch = scenario_design(report, config, slots)
        for s, b in zip(single, batch, strict=True):
            self.assertEqual((s["scenario"], s["seed"]), (b["scenario"], b["seed"]))
            for one, four in zip(scenario_routing(s["trace"])["overrides"],
                                 scenario_routing(b["trace"])["overrides"], strict=True):
                rows = four["assignments"]
                self.assertEqual(rows[0], one["assignments"][0])
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(len(set(row)) == len(row) == 8 for row in rows))

    def test_dimension_order_mesh_and_torus_dateline(self):
        f = Fabric(load_config("tpu"),20)
        path = f.route(0,31)
        slots = [0]+[f.links[e//2][0 if e%2 else 1] for e in path]
        axes = [next(i for i in range(3) if f.coords(a)[i]!=f.coords(b)[i]) for a,b in zip(slots,slots[1:])]
        self.assertEqual(axes,[1,1,1,2,2,2,0])
        cube = Fabric(load_config("tpu"),64)
        path = cube.route(1,3)
        self.assertEqual([cube.links[e//2][0 if e%2 else 1] for e in path],[0,3])
        self.assertEqual([x.split(":")[-1] for x in cube.credit_channels(path)],["0","1"])

    def test_ring_and_hierarchical_conservation(self):
        for n, size in [(4,32768), (3,20), (2,4), (32,28672), (17,1028)]:
            ranks = list(range(n))
            e = dict(id="reduce",kind="tp_all_reduce_sum",participants=ranks,dtype="INT32",
                     input_bytes_per_rank=size,logical_tensor_bytes=size)
            steps = list(rounds(e,dict(zip(ranks,ranks)),8))
            self.assertEqual(sum(adds for row in steps for _,_,_,adds in row),(n-1)*size//4)
            if n == 4:
                self.assertEqual(len(steps),6)
                self.assertEqual(sum(b for row in steps for _,_,b,_ in row),192*1024)
                self.assertEqual(sum(b for row in steps for a,_,b,_ in row if a==0),48*1024)
