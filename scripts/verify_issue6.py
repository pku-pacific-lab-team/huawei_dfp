"""Generate or audit a complete Issue #6 matrix and its physical action ledgers."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_models
from scripts.verification import ISSUE2_TEST_DIRS, discover, run_tests, save
from src.models.chip import load_hardware
from src.models.config import DecodeRequest, load_model
from src.models.decoder_kernels import DecoderKernels
from src.runtime.model_chart import ARCHITECTURES, MODELS
from src.system.placement import place, replay_capacity, resident_partition_proof
from src.system.report import check_pair, sha, snapshot
from src.system.spread import replay_scenarios, scenario_times, statistics
from src.system.replay import Replay
from src.system.topology import Fabric, digest, load_config


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def groq_reference():
    """Run the normal packet scheduler on the eight-chip reference collective."""
    cfg = load_config("tsp")
    cfg["layout"]["local_topology"] = "clique"
    fabric = Fabric(cfg,8)
    ranks = list(range(8))
    mapping = {r:r for r in ranks}
    name = "step.0/reduce"
    model = dict(stages=[dict(chips=ranks)],profiles={"p":dict(nodes=[dict(id="reduce",local_compute_cycles=0)])},
                 chips=[dict(chip_id=r,steps=[dict(block="p")]) for r in ranks],
                 schedule=[dict(id=name,depends_on=[],stage=0,profile_slot="block",profile_node="reduce")],
                 configuration=dict(hardware=dict(clock_hz=900e6)),critical_path_cycles=0)
    rows = []
    for size in (1024,8192,32768,262144,1048576,8388608):
        event = dict(id=name,kind="tp_all_reduce_sum",participants=ranks,dtype="INT32",
                     logical_tensor_bytes=size,input_bytes_per_rank=size,int32_adds=7*size//4)
        result = Replay(model,[event],fabric,mapping).run(lambda _:None)
        ns = result["system_ns"]
        rows.append(dict(bytes_per_rank=size, ns=ns, algorithm_GBps=size/ns,
                         bus_GBps=2*7/8*size/ns))
    return dict(reference="Groq ISCA 2022 Fig. 16 eight-way All-Reduce, Fig. 6a clique",
                source=cfg["sources"]["fabric"]["url"],vendor=cfg["sources"]["vendor"]["url"],
                figure_large_tensor_GBps_approx=75,
                comparison="visual plateau for scale only; publication does not specify all benchmark "
                           "and bandwidth-normalization details. Both per-rank definitions are reported.",
                one_vector_first_arrival_ns=(cfg["parameters"]["startup_ns"]["value"]+
                    cfg["parameters"]["flight_ns"]["value"]+320/(cfg["bandwidth"]["local"]["value"]*
                    cfg["parameters"]["efficiency"]["value"])), samples=rows)


def audit_timing(compute, events, case, actions):
    """Rebuild the timed DAG from inputs and reconcile it with the physical ledger."""
    run, summary = case["compute_and_network"], case["summary"]
    fabric, mapping, placement = place(compute, case["network"], case["placement"]["rank_to_slot"])
    require(placement["topology_hash"] == case["placement"]["topology_hash"], "replay topology")
    step_last_action = defaultdict(float)
    with actions.open(encoding="utf-8") as stream:
        def compare(row):
            if row["record_type"] == "event":
                row["destination_ready_ns"] = {str(k):v for k,v in row["destination_ready_ns"].items()}
            line = next(stream, None)
            require(line is not None and json.loads(line) == row,
                    f"action differs from DAG replay at {row['event_id']}")
            if row["finish_ns"] is not None:
                step = int(row["event_id"].split("/", 1)[0][5:])
                step_last_action[step] = max(step_last_action[step], row["finish_ns"])

        replayed = Replay(compute, events, fabric, mapping).run(compare)
        require(next(stream, None) is None, "extra rows after replayed actions")

    for key in ("clock_hz", "zero_network_cycles", "steps", "system_ns", "timing_status", "missing_parameters",
                "endpoint_buffer_peaks"):
        require(run[key] == replayed[key], f"{key} differs from DAG replay")
    if fabric.family == "tsp":
        windows = {str(slot): limit for slot, limit in replayed["endpoint_window_limits"].items()}
        require(run["endpoint_window_limits"] == windows, "endpoint_window_limits differs from DAG replay")
    ns, clock = replayed["system_ns"], replayed["clock_hz"]
    pure = compute["critical_path_cycles"] * 1e9 / clock if clock else None
    if ns is not None:
        cycles = 0
        for step in replayed["steps"]:
            cycles += step["compute_cycles"]
            lower = max(cycles * 1e9 / clock, step_last_action[step["step"]])
            end = step["end_ns"]
            require(end >= lower or isclose(end, lower, rel_tol=1e-12, abs_tol=1e-6),
                    f"step {step['step']} ends before required computation or communication")

    steps = compute["request"]["decode_steps"]
    expected = dict(compute_us_per_step=pure/steps/1000 if pure is not None else None,
                    system_us_per_step=ns/steps/1000 if ns is not None else None,
                    added_us_per_step=(ns-pure)/steps/1000 if ns is not None else None,
                    steps_per_second=steps*1e9/ns if ns else None,
                    timing_status=replayed["timing_status"])
    rebuilt = replay_capacity(compute, mapping, fabric, events, replayed)
    cap = case["capacity"]
    level = rebuilt["level"]
    rows = cap["rank_peaks"]
    by_rank = {row["rank"]: row for row in rows}
    require(len(rows) == len(by_rank) == len(rebuilt["rank_peaks"]), f"{level} rank inventory differs from replay")
    for row in rebuilt["rank_peaks"]:
        rank = row["rank"]
        require(by_rank.get(rank) == row, f"{level} capacity differs from replay at rank {rank} (slot {row['slot']})")
    fields = ("level", "chip_capacity_bytes", "unit_capacity_bytes", "tightest_rank", "peak_utilization",
              "logical_weight_lower_bound_bytes", "logical_kv_bytes")
    if fabric.family == "tsp" and ns is not None:
        fields += ("tightest_slot", "forwarding_peak_bytes")
    for key in fields:
        require(cap[key] == rebuilt[key], f"{level} {key} differs from replay")
    expected["peak_memory_utilization"] = rebuilt["peak_utilization"]
    for key, value in expected.items():
        require(summary[key] == value, f"summary {key} differs from DAG replay")


def audit_minimum(cap, summary, compute, chips):
    scope, model = summary["scope"], summary["model"]
    stages = compute["stages"]
    backbone = scope == "backbone"
    tsp = summary["architecture"] in ("tsp", "tsp_cim")
    minimum = cap["minimum"]
    if tsp:
        arch = summary["architecture"]
        kernels = DecoderKernels(arch, load_hardware(arch), "count")
        rebuilt = resident_partition_proof(model, load_model(model), DecodeRequest(**compute["request"]),
                                           kernels, backbone=backbone)
        require(rebuilt is not None and minimum["resident_partition_proof"] == rebuilt,
                f"{scope} proof differs from the native per-rank capacity calculation")
    require(summary["active_chips"] == summary["minimum_active_chips"] == minimum["lower"]
            == minimum["upper"] == minimum["global_minimum"] == chips,
            f"{scope} placement must attain its proven active chip minimum")
    compulsory = cap["logical_weight_lower_bound_bytes"] + cap["logical_kv_bytes"]
    chip_bytes = cap["chip_capacity_bytes"]
    aggregate = minimum["aggregate_lower"]
    require((aggregate - 1) * chip_bytes < compulsory <= aggregate * chip_bytes, "aggregate capacity bound")
    if not tsp:
        require(aggregate == chips, "HBM capacity must exclude one fewer chip")
    elif model == "llama3_70b":
        proof = minimum["resident_partition_proof"]
        table, prefix = proof["max_layers_by_tp"], proof["prefix_lower_bounds"]
        layers = stages[-1]["layers"][1]
        require([r["tp"] for r in table] == list(range(1,65)), "LLaMA proof must cover all legal TP widths")
        require(len(prefix) == layers + 1 and prefix[0] == 0 and prefix[-1] == proof["lower"] == chips,
                "LLaMA prefix lower bound endpoints")
        roles = {(False, False): "decoder_only", (True, False): "with_embedding",
                 (False, True): "with_head", (True, True): "with_both"}
        # Along every legal sequence of cuts these inequalities sum to a lower bound on total chips.
        for end in range(1, layers + 1):
            for start in range(end):
                key = "decoder_only" if backbone else roles[start == 0, end == layers]
                require(all(prefix[end] <= prefix[start] + r["tp"] for r in table if end-start <= r[key]),
                        "LLaMA resident bound overstates cost of a legal stage")
        for stage in stages:
            start, end = stage["layers"]
            row = table[len(stage["chips"]) - 1]
            role = "decoder_only" if backbone else roles[start == 0, end == layers]
            require(end - start <= row[role], "LLaMA proof excludes feasible stage")
    elif backbone:
        proof = minimum["resident_partition_proof"]
        begin, end = stages[0]["layers"][0], stages[-1]["layers"][1]
        require(proof["layer_interval"] == [begin, end] == [30, 34], "backbone MoE proof interval")
        kv, rope = proof["kv_bytes_per_layer_rank"], proof["rope_bytes_per_attention_rank"]
        require((chip_bytes-rope)//kv == proof["max_layers_per_stage"] == 2, "backbone MLA capacity")
        costs = {}
        for item in proof["stage_lower_bounds"]:
            require(item["dense"] == 0 and not item["embedding"] and not item["head"], "backbone stage roles")
            lower, by_tp = item["chips"], item["attention_tp_chip_lower_bounds"]
            require(len(by_tp) >= lower-1 and all(x is None or x >= lower for x in by_tp),
                    "unexplained attention TP below stage bound")
            costs[item["moe"]] = lower
        require(costs == {1:54, 2:108}, "backbone MoE stage bounds")
        require(proof["packing_exclusions"] == [dict(layers=[begin, begin+1], attention_tp=4, chips=53,
                                                     max_experts=256, required_experts=257)],
                "backbone MoE expert packing")
        prefix = [0]
        for n in range(1, end-begin+1):
            prefix.append(min(prefix[n-count]+cost for count,cost in costs.items() if count <= n))
        require(prefix == proof["prefix_lower_bounds"] and prefix[-1] == proof["lower"] == chips,
                "backbone MoE prefix capacity bound")
    else:
        proof = minimum["resident_partition_proof"]
        require(proof["lower"] == chips and proof["max_layers_per_stage"] == 2 and
                {(e["chips"], e["max_experts"], e["required_experts"]) for e in proof["packing_exclusions"]}
                == {(53, 256, 257), (62, 256, 257)}, "MoE stage packing exclusions")


def audit(folder, arch, model, scope):
    case_dir = folder/arch/model
    case = json.loads((case_dir/"system.json").read_bytes())
    run, summary, prov = case["compute_and_network"], case["summary"], case["provenance"]
    require((summary["architecture"],summary["model"],summary["scope"],prov["run_id"]) ==
            (arch,model,scope,folder.name),"case identity")
    inputs = [folder/p["path"] for p in prov["inputs"]]
    require(all(sha(p)==ref["sha256"] for p,ref in zip(inputs,prov["inputs"])),"input hashes")
    compute, network = [json.loads(p.read_bytes()) for p in inputs]
    contracts = check_pair(compute, network, arch, model, scope)
    require(prov["network_sha256"] == digest(case["network"]) and
            prov["logical_events_sha256"] == digest(contracts), "network configuration or logical event hash")
    if model == "deepseek_r1":
        samples = case["route_scenarios"]
        fabric, mapping, _ = place(compute, case["network"], case["placement"]["rank_to_slot"])
        expected = replay_scenarios(compute, fabric, mapping, run_models.SIMULATORS[model], load_hardware(arch))
        require(len(samples) == summary["route_sample_count"] and samples == expected,
                "route scenario trace, physical classification or replayed latency differs")
        for name, times in scenario_times(samples).items():
            require(all(summary[f"{name}_{k}_us_per_step"] == v for k,v in statistics(times).items()),
                    "route scenario summary differs from seeds")
    else:
        require(summary["route_sample_count"] == 0, "unexpected LLaMA route scenarios")
    require(compute["critical_path_cycles"] == run["zero_network_cycles"],"zero-network cycles")
    cap = case["capacity"]
    tsp = arch in ("tsp","tsp_cim")
    if tsp and run["system_ns"] is None:
        require(cap.get("forwarding_capacity_status") == "missing_timing" and cap["peak_utilization"] is None,
                "untimed forwarding capacity must be unverified")
    else:
        require(cap["peak_utilization"] <= 1,"capacity limit")
    for item in (case["network"]["parameters"] | case["network"]["bandwidth"]).values():
        source = case["network"]["sources"][item["source_id"]]
        require(item["unit"] and source["type"] and (source["url"] or source["type"]=="engineering_assumption"),
                "unattributed parameter")
    actions = case_dir/"actions.jsonl"
    require(sha(actions)==prov["actions_sha256"],"action hash")
    audit_timing(compute, contracts, case, actions)
    expected = {e["id"]: e for e in contracts}
    event_rows = {}
    by_event = defaultdict(Counter)
    links, until = Counter(), {}
    frame_bytes, max_hops = 0, 0
    mapping = case["placement"]["rank_to_slot"]
    in_flight, transit_changes, buffer_changes = {}, defaultdict(list), defaultdict(list)
    endpoint_rates = defaultdict(list)
    # Order-independent signature of each static packet/hop decision. TSP/CIM
    # can have different event times and interleave the same sends differently.
    modulus = 1 << 256
    signature = 0
    timed = run["system_ns"] is not None
    with actions.open(encoding="utf-8") as stream:
        for line in stream:
            a = json.loads(line)
            name = a["event_id"]
            require(name in expected,"unknown event in action file")
            if a["record_type"] == "event":
                require(name not in event_rows,"duplicate event")
                event_rows[name] = a
                continue
            size = a["bytes"]
            kind = a["action"]
            row = by_event[name]
            fields = (name,a["round"],a["send"],a["offset"],a["src_rank"],a["dst_rank"],
                      size,kind,a.get("link"),a.get("hop"))
            signature = (signature + int.from_bytes(sha256(repr(fields).encode()).digest(),"big")) % modulus
            if kind == "add":
                row["int32_adds"] += a["int32_adds"]
                if timed:
                    buffer_changes[f"rx:{a['to_slot']}"].append((a["rx_scratch_release_ns"],-size))
            elif kind == "hop":
                key = f"link:{a['link']}"
                max_hops = max(max_hops,a["hop"]+1)
                if tsp:
                    layout = case["network"]["layout"]
                    live = layout["nodes_per_rack"]-layout["spare_nodes_per_rack"]
                    require(all(slot//layout["slots_per_node"]%layout["nodes_per_rack"] < live for slot in
                                (a["from_slot"],a["to_slot"])), "hot spare used by workload")
                    frame_bytes += a["frame_bytes"]
                if arch=="ascend":
                    server = case["network"]["layout"]["server_size"]
                    crossing = mapping[str(a["src_rank"])]//server != mapping[str(a["dst_rank"])]//server
                    require((a["medium"]=="roce") == crossing, "NPU RoCE physical path")
                links[key] += size
                row["hop_payload_bytes"] += size
                if a["hop"] == 0:
                    row["endpoint_tx_bytes"] += size
                if a["last_hop"]:
                    row["rx_bytes"] += size
                if timed:
                    resources = [key]
                    if a["shared_pool"]:
                        resources.append(a["shared_pool"])
                    if a["hop"] == 0:
                        resources.append(f"tx:{a['from_slot']}:{a['link']}")
                    if a["last_hop"]:
                        resources.append(f"rx:{a['to_slot']}:{a['link']}")
                    start = a["start_ns"]
                    reserved = a.get("reservation_ns", a["serialization_ns"])
                    staging = min(size,320) if tsp else size
                    if a["hop"] == 0:
                        buffer_changes[f"tx:{a['from_slot']}"].extend(((start,staging),(start+reserved,-staging)))
                    if a["last_hop"]:
                        buffer_changes[f"rx:{a['to_slot']}"].append((start,size if a["reduction_receive"] else staging))
                        if not a["reduction_receive"]:
                            buffer_changes[f"rx:{a['to_slot']}"].append((a["rx_scratch_release_ns"],-staging))
                    if not tsp:
                        rate = size / a["serialization_ns"]
                        changes = ((start, rate), (start+reserved, -rate))
                        if a["hop"] == 0:
                            endpoint_rates["tx", a["from_slot"]].extend(changes)
                        if a["last_hop"]:
                            endpoint_rates["rx", a["to_slot"]].extend(changes)
                    if tsp or arch=="tpu":
                        packet = name, a["round"], a["send"], a["offset"]
                        vector = (case["network"]["forwarding"]["vector_payload_bytes"] if tsp else
                                  case["network"]["parameters"]["ici_fragment_bytes"]["value"])
                        serialized = size
                        if tsp:
                            frames = (size+vector-1)//vector
                            require(a["frame_bytes"] == frames*328, "TSP physical vector encoding")
                            serialized = frames*vector
                        else:
                            buffer_changes[a["credit_channel"]].append((start,size))
                            if a["last_hop"]:
                                buffer_changes[a["credit_channel"]].append((a["credit_release_ns"],-size))
                        first = a["first_vector_arrival_ns"]
                        flight = case["network"]["parameters"]["flight_ns"]["value"]
                        require(isclose(first, start + min(serialized, vector)/serialized*a["serialization_ns"] + flight,
                                        rel_tol=0, abs_tol=1e-6), "first vector timing")
                        require(isclose(a["finish_ns"], start + reserved + flight, rel_tol=0, abs_tol=1e-6),
                                "vector train tail timing")
                        if a["hop"]:
                            prev = in_flight.pop(packet)
                            require(prev["hop"]+1 == a["hop"] and prev["to_slot"] == a["from_slot"]
                                    and start+1e-6 >= prev["first_vector_arrival_ns"]
                                    and a["finish_ns"]+1e-6 >= prev["finish_ns"], "vector train continuity")
                            if tsp:
                                transit_changes[a["from_slot"]].extend(((prev["start_ns"], size),(start+reserved, -size)))
                            else:
                                buffer_changes[prev["credit_channel"]].append((start+reserved+flight,-size))
                        if not a["last_hop"]:
                            in_flight[packet] = a
                    for res in resources:
                        require(until.get(res,0) <= start+1e-6,f"overlap on {res}")
                        until[res] = start+reserved
                    bw = case["network"]["bandwidth"][a["medium"]]["value"]
                    require(a["serialization_ns"]+1e-7 >= size/bw,"nominal bandwidth exceeded")
                    require(a["finish_ns"]+1e-7 >= start+a["serialization_ns"],"hop duration")
            elif kind != "launch":
                raise ValueError(f"Unknown action {kind}")
    if timed:
        require(not in_flight, "unterminated vector train")
        limit = case["network"]["parameters"]["endpoint_gbps"]["value"] * case["network"]["parameters"]["efficiency"]["value"]
        for endpoint, changes in endpoint_rates.items():
            active_rate = 0.0
            for _, delta in sorted(changes):
                active_rate += delta
                require(active_rate <= limit or isclose(active_rate, limit, rel_tol=1e-9),
                        f"aggregate bandwidth exceeded at endpoint {endpoint}")
        for buffer,changes in buffer_changes.items():
            limit = case["network"]["parameters"]["credit_window_bytes" if buffer.startswith("ici_credit:") else "packet_bytes"]["value"]
            if tsp:
                limit = run["endpoint_window_limits"][buffer.split(":")[1]]
            live = peak = 0
            for _,delta in sorted(changes):
                live += delta
                peak = max(peak,live)
                require(0 <= live <= limit, f"buffer limit {buffer}")
            require(live == 0, f"unreleased buffer {buffer}")
            if not buffer.startswith("ici_credit:"):
                side,slot = buffer.split(":")
                require(peak == run["endpoint_buffer_peaks"][f"{side}_buffer:{slot}"],"endpoint buffer peak")
    if timed and tsp:
        peaks = {}
        for slot, changes in transit_changes.items():
            live = peak = 0
            for _, delta in sorted(changes):
                live += delta
                peak = max(peak, live)
            require(live == 0, "unreleased transit SRAM")
            peaks[str(slot)] = peak
        require(peaks == run["forwarding_fifo_peak_bytes"], "transit SRAM ledger")
        require(cap["forwarding_capacity_status"] == "checked", "transit SRAM coverage")
        for row in cap["rank_peaks"]:
            transit = peaks.pop(str(row["slot"]), 0)
            require(row["forwarding_reserve_bytes"] == transit and
                    row["peak_bytes"] == row["local_peak"]["required_bytes"] + row["communication_scratch_bytes"] + transit,
                    "active slot transit SRAM")
            require(row["peak_bytes"] <= cap["chip_capacity_bytes"] and
                    max(row["unit_peak_bytes"]) <= cap["unit_capacity_bytes"], "active slot SRAM limit")
        require(peaks == cap["forwarding_only_slots"] and
                max(peaks.values(), default=0) <= min(cap["unit_capacity_bytes"], cap["chip_capacity_bytes"]),
                "forwarding-only slot SRAM")
    if tsp:
        require(frame_bytes==run["frame_byte_hops"],"encoded byte-hops")
    require(set(event_rows)==set(expected),"event coverage")
    counts, reductions = Counter(), Counter()
    pp_bytes = Counter()
    allreduce_bytes = Counter()
    for name,e in expected.items():
        a = event_rows[name]
        traffic = by_event[name]
        step = int(name.split("/",1)[0][5:])
        counts[step,e["kind"]] += 1
        require(traffic["rx_bytes"]==traffic["endpoint_tx_bytes"],"remote delivery conservation")
        for field in ("hop_payload_bytes","endpoint_tx_bytes","int32_adds"):
            require(traffic[field]==a.get(field,0),f"{name} {field}")
        require(traffic["int32_adds"]==e.get("int32_adds",0),"reduction arithmetic")
        if "deliveries" in e:
            require(traffic["endpoint_tx_bytes"] == e["logical_tensor_bytes"]*
                    sum(d["source"]!=d["destination"] for d in e["deliveries"]),"unicast replication")
        elif "input_shards" in e:
            require(traffic["endpoint_tx_bytes"] == sum(s["payload_bytes"] for s in e["input_shards"]
                    for d in e["destinations"] if s["chip"]!=d),"gather shard bytes")
        if e["kind"] == "pp_activation":
            pp_bytes[step,a["route_class"]] += traffic["endpoint_tx_bytes"]
        if e["kind"] == "tp_all_reduce_sum":
            reductions[step,len(e["participants"])] += 1
            allreduce_bytes[step] += traffic["endpoint_tx_bytes"]
    require(dict(links)=={k:v["payload_bytes"] for k,v in case["directed_links"].items()},"directed-link bytes")
    require(sum(links.values())==summary["hop_payload_bytes"],"matrix hop bytes")
    require(sum(r["endpoint_tx_bytes"] for r in by_event.values())==summary["endpoint_tx_bytes"],"matrix TX bytes")
    require(isclose(sum(s["system_ns"] for s in run["steps"]),run["system_ns"]) if timed else bool(run["missing_parameters"]),
            "per-step elapsed time")
    nsteps = compute["request"]["decode_steps"]
    rack_aligned = (scope == "backbone" and model == "deepseek_r1" and tsp
                    and summary["active_chips"] == 256)
    if rack_aligned:
        require(summary["allocated_slots"] == 256 and summary["installed_slots"] == 288,
                "four 64-chip racks plus four spare nodes")
        for i, stage in enumerate(compute["stages"]):
            groups = [stage["attention_chips"], *stage["expert_groups"]]
            slots = [[mapping[str(c)] for c in group] for group in groups]
            require(stage["layers"] == [30+i, 31+i] and
                    slots == [list(range(72*i+8*j, 72*i+8*(j+1))) for j in range(8)],
                    "one attention node and seven expert nodes in each layer rack")
        require(all(s["actual_cross_rack_bytes"] == 0 for s in samples), "off-rack expert dispatch or return")
    if scope == "backbone":
        llama = model == "llama3_70b"
        chips = (320 if llama else 216) if tsp else (3 if llama else 2)
        if rack_aligned:
            chips = 256
        for i in range(nsteps):
            require(counts[i,"pp_activation"] == ((79 if llama else 3) if tsp else (2 if llama else 1)),"PP count")
            if tsp and llama:
                require(reductions[i,4]==160 and allreduce_bytes[i]==30*1024**2,"TP4 reduction total")
                require(pp_bytes[i,"intra_node"]==40*32768 and pp_bytes[i,"inter_node"]==39*32768,"PP rack mapping")
            if tsp and not llama:
                require({p: n for (s, p), n in reductions.items() if s == i} ==
                        ({8: 40} if rack_aligned else {4: 4, 8: 24, 16: 4}),
                        "seven-group backbone reductions")
                require([counts[i,k] for k in ("ep_dispatch","ep_return","moe_output_broadcast")]==[36,36,4],
                        "expert delivery counts")
            if not tsp:
                require(counts[i,"ep_dispatch"]==0 and counts[i,"ep_return"]==0,"colocated experts")
        require(not any("embedding" in n["id"] or "/head/" in n["id"] for n in compute["schedule"]),"backbone boundary")
    else:
        stages = compute["stages"]
        first = stages[0].get("attention_chips", stages[0]["chips"])
        last = stages[-1].get("attention_chips", stages[-1]["chips"])
        for i in range(1, nsteps):
            require(counts[i,"decode_feedback"] == int(any(d != last[0] for d in first)), "cross-step feedback")
        require(any(n.get("service")=="external_token_selection" for n in compute["schedule"]),"selection boundary")
        require(any("embedding" in n["id"] for n in compute["schedule"]),"embedding boundary")
        chips = (330 if tsp else 3) if model == "llama3_70b" else (3173 if tsp else {"ascend":22, "tpu":20}[arch])
        for i in range(nsteps):
            require(counts[i,"pp_activation"] == len(stages)-1, "full pipeline transfers")
    if tsp and model == "deepseek_r1" and scope == "full":
        require(case["placement"]["hot_spare_slots"] == 400 and summary["installed_slots"] == 3600,
                "active minimum and spare inventory")
    if tsp and not timed:
        minimum = cap["minimum"]
        require(summary["active_chips"] == chips and minimum["status"] == "missing_timing"
                and minimum["upper"] is None and minimum["global_minimum"] is None
                and summary["minimum_active_chips"] is None,
                "untimed placement has no verified feasible upper bound")
    elif rack_aligned:
        bounds = cap["minimum"]
        require(bounds["lower"] <= bounds["upper"] <= chips and
                summary["minimum_active_chips"] == bounds["global_minimum"] and
                (bounds["global_minimum"] is None or bounds["global_minimum"] == bounds["lower"] == bounds["upper"]),
                "reported minimum is independent of the selected 256-chip placement")
    else:
        audit_minimum(cap, summary, compute, chips)
    return dict(status="passed" if timed else "missing_parameters", system_sha256=sha(case_dir/"system.json"),
                actions_sha256=prov["actions_sha256"], source_sha256=prov["source_sha256"],
                input_origin=prov["input_origin"], zero_network_cycles=run["zero_network_cycles"],
                topology=case["placement"]["topology_hash"], mapping=case["placement"]["mapping_hash"],
                logical_events=prov["logical_events_sha256"], packet_decisions=f"{signature:064x}",
                max_observed_hops=max_hops, frame_byte_hops=frame_bytes if tsp else None,
                directed_link_bytes=links, event_count=len(expected),
                minimum_active_chips=cap["minimum"]["global_minimum"], summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=("backbone","full"),required=True)
    parser.add_argument("--run-dir",type=Path,help="Audit a previously published eight-case matrix")
    args = parser.parse_args(argv)
    folder = args.run_dir.resolve() if args.run_dir else run_models.main(
        ["--system"] + (["--backbone"] if args.scope=="backbone" else []))
    report = dict(run_id=folder.name, scope=args.scope, cases={}, errors=[], groq_reference=groq_reference())
    before = snapshot(ROOT)
    try:
        with (folder/"summary.csv").open(encoding="utf-8",newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows)==8,"summary must contain eight cases")
        ElementTree.parse(folder/"latency.svg")
        for arch in ARCHITECTURES:
            for model in MODELS:
                key = f"{arch}/{model}"
                try:
                    evidence = audit(folder,arch,model,args.scope)
                    selected = [r for r in rows if r["architecture"]==arch and r["model"]==model]
                    summary = evidence.pop("summary")
                    require(len(selected)==1 and all(selected[0][k]==(str(v) if v is not None else "")
                            for k,v in summary.items()),"summary CSV differs from case")
                    require(evidence["source_sha256"]==before["source_sha256"],"stale simulator source")
                    require(evidence["input_origin"]=="generated_in_same_worktree","formal matrix requires fresh model inputs")
                    report["cases"][key] = evidence
                except (ValueError,KeyError,OSError,TypeError) as exc:
                    report["cases"][key] = dict(status="failed",error=str(exc))
                    report["errors"].append(f"{key}: {exc}")
        for model in MODELS:
            l,r = [report["cases"][f"{a}/{model}"] for a in ("tsp","tsp_cim")]
            for field in ("topology","mapping","logical_events","packet_decisions","directed_link_bytes"):
                require(field in l and l[field]==r.get(field),f"TSP/CIM {model}: {field}")
    except (ValueError,KeyError,OSError,ElementTree.ParseError) as exc:
        report["errors"].append(str(exc))
    for evidence in report["cases"].values():
        evidence.pop("directed_link_bytes",None)
    logs = folder/"verification"
    logs.mkdir(exist_ok=True)
    _, counts, passed = run_tests(discover(("tests/system",)),logs)
    native_logs = logs/"native"
    native_logs.mkdir(exist_ok=True)
    _, native_counts, native_passed = run_tests(discover(ISSUE2_TEST_DIRS),native_logs)
    report.update(unit_tests=counts, native_single_chip_tests=native_counts,
                  same_sources=snapshot(ROOT)["source_sha256"]==before["source_sha256"])
    report["passed"] = (passed and native_passed and not report["errors"] and report["same_sources"] and
                        all(e["status"]=="passed" for e in report["cases"].values()))
    save(folder/"acceptance.json",report)
    print(folder/"acceptance.json",report["passed"],flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
