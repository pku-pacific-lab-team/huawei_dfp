import unittest

from src.system.placement import capacity
from src.system.replay import Replay
from src.system.topology import Fabric, load_config


def replay(deliveries, *, missing=False, low_rate=False, arch="ascend", size=960, rates=None, startup=0, flight=0,
           clique=False, parameters=None):
    ranks = sorted({r for pair in deliveries for r in pair} or {0})
    cfg = load_config(arch)
    if clique:
        cfg["layout"]["local_topology"] = "clique"
    if arch == "tsp":
        cfg["parameters"]["sram_direction_gbps"]["value"] = 2200
    for medium, rate in (rates or {}).items():
        cfg["bandwidth"][medium]["value"] = rate
    for k,v in dict(efficiency=1, startup_ns=startup, flight_ns=flight, endpoint_gbps=100).items():
        cfg["parameters"][k]["value"] = v
    for k,v in (parameters or {}).items():
        cfg["parameters"][k]["value"] = v
    if missing:
        cfg["parameters"]["flight_ns"]["value"] = None
    if low_rate:
        cfg["parameters"]["endpoint_gbps"]["value"] = 5
    nodes = [dict(id="step.0/input", depends_on=[], chips=ranks, operation="input")]
    events = []
    ends = []
    for i,(a,b) in enumerate(deliveries):
        name = f"step.0/send{i}"
        ends.append(name)
        nodes.append(dict(id=name,depends_on=["step.0/input"],chips=[a,b],operation="pp_activation"))
        events.append(dict(id=name,kind="pp_activation",participants=[a,b],logical_tensor_bytes=size,
                           dtype="INT8",deliveries=[dict(source=a,destination=b)]))
    nodes.append(dict(id="model.hidden",depends_on=ends or ["step.0/input"], chips=ranks,operation="output"))
    report = dict(chips=[dict(chip_id=c) for c in ranks], stages=[], profiles={}, schedule=nodes,
                  configuration=dict(hardware=dict(clock_hz=1e9)),critical_path_cycles=0)
    f = Fabric(cfg,max(ranks)+1)
    actions = []
    run = Replay(report,events,f,dict(zip(ranks,ranks))).run(actions.append)
    return run,actions


class ReplayTests(unittest.TestCase):
    def test_tsp_cut_through_and_short_tail(self):
        # The last 60 valid bytes occupy a full physical vector.
        for node_rate, finish in ((10, 328), (20, 312), (5, 424)):
            with self.subTest(node_rate=node_rate):
                run, actions = replay([(2,8)], arch="tsp", size=700, startup=200,
                                      clique=True, rates={"local":10, "node":node_rate})
                hops = [a for a in actions if a.get("action") == "hop"]
                self.assertEqual([a["medium"] for a in hops], ["local", "node"])
                self.assertEqual(sum(a.get("action")=="launch" for a in actions), 1)
                self.assertEqual(hops[0]["finish_ns"], 296)
                self.assertEqual(hops[0]["frame_bytes"], 3*328)
                self.assertEqual(hops[1]["start_ns"], 232)
                self.assertEqual(run["system_ns"], finish)
                self.assertEqual(run["totals"]["hop_payload_bytes"], 1400)
                self.assertEqual(run["forwarding_fifo_peak_bytes"], {0:700})

    def test_busy_tsp_link_increases_local_sram_reservation(self):
        run, actions = replay([(2,8),(3,8)], arch="tsp", size=640, clique=True, rates={"local":10, "node":2})
        outbound = [a for a in actions if a.get("action")=="hop" and a["hop"]==1]
        self.assertEqual(len(outbound), 2)
        self.assertGreaterEqual(outbound[1]["start_ns"], outbound[0]["finish_ns"])
        self.assertEqual(run["forwarding_fifo_peak_bytes"], {0:1280})
        self.assertIsNone(replay([(2,8)], arch="tsp", missing=True)[0]["forwarding_fifo_peak_bytes"])

    def test_tsp_multihop_matches_explicit_vector_pipeline(self):
        rates = {"local":11, "node":4, "rack":25}
        flight = 17
        for size in (4, 320, 321, 640, 32768, 32772):
            with self.subTest(size=size):
                run, rows = replay([(7,83)], arch="tsp", size=size, rates=rates, startup=200, flight=flight)
                launches = [r for r in rows if r.get("action") == "launch"]
                self.assertEqual(sum(r["bytes"] for r in launches),size)
                self.assertTrue(all(r["bytes"] <= 32768 for r in launches))
                if size > 8192:
                    self.assertGreater(len(launches),1)
                for launch in launches:
                    hops = [r for r in rows if r.get("action") == "hop" and r["offset"] == launch["offset"]]
                    self.assertGreaterEqual(len(hops), 2)
                    lengths = [320 for n in range(0, launch["bytes"], 320)]
                    arrivals = [launch["finish_ns"]] * len(lengths)
                    for hop in hops:
                        self.assertGreaterEqual(hop["start_ns"] + 1e-7, arrivals[0])
                        free = hop["start_ns"]
                        for j, length in enumerate(lengths):
                            free = max(free, arrivals[j]) + length / rates[hop["medium"]]
                            arrivals[j] = free + flight
                        self.assertAlmostEqual(hop["first_vector_arrival_ns"], arrivals[0])
                        self.assertAlmostEqual(hop["finish_ns"], arrivals[-1])
                self.assertAlmostEqual(run["system_ns"], max(r["finish_ns"] for r in rows if r.get("last_hop")))

    def test_transit_counts_against_active_and_forwarding_only_hemispheres(self):
        r = dict(profiles={"p":dict(capacity=dict(capacity_bytes=4096,unit_capacity_bytes=2048))},
                 chips=[dict(chip_id=0, peak=dict(required_bytes=2700,node="layer"), unit_peak_bytes=[1900,800],
                             resident_bytes_per_unit={})])
        with self.assertRaisesRegex(ValueError, "rank 0"):
            capacity(r, {0:3}, 64, {0}, forwarding={3:90})
        with self.assertRaisesRegex(ValueError, "forwarding-only slot 7"):
            capacity(r, {0:3}, 64, {0}, forwarding={7:2049})

    def test_sharing_and_full_duplex(self):
        self.assertEqual(replay([(0,1),(0,1)])[0]["system_ns"],64)
        self.assertEqual(replay([(0,1),(1,0)])[0]["system_ns"],32)
        self.assertEqual(replay([(0,1),(2,3)])[0]["system_ns"],32)
        self.assertEqual(replay([(0,4),(5,1)])[0]["system_ns"],60)
        self.assertEqual(replay([(0,1)],low_rate=True)[0]["system_ns"],192)

    def test_missing_keeps_bytes(self):
        run,actions = replay([(0,2)],missing=True)
        self.assertIsNone(run["system_ns"])
        self.assertEqual(run["totals"]["hop_payload_bytes"],960)
        self.assertIn("flight_ns",run["missing_parameters"])
        self.assertTrue(all(a["finish_ns"] is None for a in actions))

    def test_endpoint_rates_are_shared_per_chip_and_direction(self):
        for arch in ("ascend", "tpu"):
            for pairs in ([(0,1), (0,2)], [(1,0), (2,0)]):
                with self.subTest(arch=arch, pairs=pairs):
                    run, _ = replay(pairs, arch=arch, low_rate=True)
                    self.assertEqual(run["system_ns"], 384)
            run, _ = replay([(0,1), (1,0)], arch=arch, low_rate=True)
            self.assertEqual(run["system_ns"], 192)

        # Independent links may overlap when their combined rate fits the endpoint.
        for limit, elapsed in ((5, 480), (4, 800)):
            run, _ = replay([(0,1), (0,4)], rates={"hccs":3, "pcie":2},
                            parameters={"endpoint_gbps":limit}, size=960)
            self.assertEqual(run["system_ns"], elapsed)

    def test_single_rank(self):
        run,actions = replay([])
        self.assertEqual(actions,[])
        self.assertEqual(run["system_ns"],0)
        self.assertEqual(run["zero_network_cycles"],0)

    def test_reject_scratch_overflow(self):
        r = dict(profiles={"p":dict(capacity=dict(capacity_bytes=4096,unit_capacity_bytes=2048))},
                 chips=[dict(chip_id=0,peak=dict(required_bytes=3800,node="dense"),
                            unit_peak_bytes=[1800,2000])])
        with self.assertRaisesRegex(ValueError,"rank 0"):
            capacity(r,{0:3},64,{0})

    def test_multihop_continuity(self):
        run,actions = replay([(0,8)])
        hops = [a for a in actions if a.get("action") == "hop"]
        self.assertEqual([a["hop"] for a in hops],[0,1])
        for left,right in zip(hops,hops[1:]):
            self.assertEqual(left["finish_ns"],right["start_ns"])
            self.assertEqual(left["to_slot"],right["from_slot"])
        self.assertEqual(run["totals"]["hop_payload_bytes"],2*960)

    def test_multiport_and_credit_backpressure(self):
        run, rows = replay([(0,1),(0,7)],arch="tsp",size=320)
        hops = [r for r in rows if r.get("action")=="hop"]
        self.assertEqual([r["start_ns"] for r in hops],[0,0])
        self.assertEqual(run["frame_byte_hops"],656)
        def ici(window):
            return replay([(0,3),(0,3),(0,3)],arch="tpu",size=1024,flight=80,
                          parameters={"packet_bytes":1024,"credit_window_bytes":window})[0]["system_ns"]
        self.assertGreater(ici(1024),ici(3072))

    def test_slow_receiver_retains_one_reduction_packet(self):
        ranks = [0,1,2,3]
        cfg = load_config("tsp")
        cfg["parameters"]["reduce_adds_ns"]["value"] = 0.01
        cfg["parameters"]["packet_bytes"]["value"] = 64
        events = [dict(id="step.0/reduce",kind="tp_all_reduce_sum",participants=ranks,dtype="INT32",
                       logical_tensor_bytes=1024,input_bytes_per_rank=1024,int32_adds=768)]
        profiles = {"p":dict(nodes=[dict(id="reduce",local_compute_cycles=0)],capacity=dict(unit_capacity_bytes=1024))}
        report = dict(stages=[dict(chips=ranks)],profiles=profiles,
                      chips=[dict(chip_id=i,steps=[dict(block="p")],unit_peak_bytes=[960,960]) for i in ranks],
                      schedule=[dict(id=events[0]["id"],depends_on=[],stage=0,profile_slot="block",profile_node="reduce")],
                      configuration=dict(hardware=dict(clock_hz=1e9)),critical_path_cycles=0)
        records = []
        Replay(report,events,Fabric(cfg,4),dict(zip(ranks,ranks))).run(records.append)
        arrivals = {}
        changes = {}
        for row in records:
            if row.get("action") == "hop" and row["last_hop"]:
                dest = row["dst_rank"]
                deltas = changes.setdefault(dest,[])
                deltas.append((row["start_ns"],row["bytes"]))
                if row["reduction_receive"]:
                    arrivals[row["round"],row["send"],row["offset"]] = row["finish_ns"]
                else:
                    deltas.append((row["rx_scratch_release_ns"],-row["bytes"]))
            elif row.get("action") == "add":
                self.assertGreaterEqual(row["start_ns"],arrivals.pop((row["round"],row["send"],row["offset"])))
                changes[row["dst_rank"]].append((row["rx_scratch_release_ns"],-row["bytes"]))
        self.assertFalse(arrivals)
        for deltas in changes.values():
            used = 0
            for _,delta in sorted(deltas):
                used += delta
                self.assertTrue(0 <= used <= 64)
            self.assertEqual(used,0)
