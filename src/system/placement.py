"""Place model ranks and bound the resident-memory requirement."""
from itertools import product
from math import ceil

from ..models.block_graph import BlockCapacityError, widths
from ..models.config import DecodeRequest, load_model
from ..models.configuration import model_configuration
from ..models.decoder_kernels import DecoderKernels
from ..models.deepseek_placement import compact_tsp_stages, simulated_layers, uniform_stages
from ..models.llama_block import tp_layout
from ..models.llama_model import ModelProfiles, resident
from ..models.llama_placement import uniform_plan
from .deepseek_minimum import resident_lower_bound
from .replay import Replay
from .topology import Fabric, digest


def compact_full_stages(model, arch):
    """Resident placements used for the reference full-system replay."""
    c = load_model(model)
    layers = c["num_hidden_layers"]
    tsp = arch in ("tsp", "cim_tsp")
    if model == "llama3_70b":
        if not tsp:
            return uniform_plan(layers, 3, 1)
        stages, offset = [], 0
        for layer in range(layers):
            width = 9 if layer in (0, layers - 1) else 4
            stages.append(dict(layers=[layer, layer + 1], chips=list(range(offset, offset + width))))
            offset += width
        return stages
    if tsp:
        return compact_tsp_stages(c)
    if arch == "ascend":
        chips = list(range(22))
        groups = [chips[i:i + 2] for i in range(1, len(chips), 2)]
        owners = [min(i // 25, len(groups) - 1) for i in range(c["n_routed_experts"])]
    elif arch in ("h100", "a100"):
        chips = list(range(12))
        groups = [chips[i:i + 2] for i in range(0, len(chips), 2)]
        owners = [min(i // 43, len(groups) - 1) for i in range(c["n_routed_experts"])]
    else:
        chips = list(range(20))
        groups = [chips[:1], chips[1:]]
        owners = [int(i >= 5) for i in range(c["n_routed_experts"])]
    return [dict(layers=[0, layers], chips=chips, attention_chips=chips[:1],
                 expert_groups=groups, expert_owners=owners, shared_group=len(groups) - 1)]


def high_compute_stages(model, arch, *, backbone=False, hbm_chips=64):
    """One PP stage on 8 or 64 Ascend/TPU chips, compact placement for TSP/CIM."""
    if hbm_chips not in (8, 64):
        raise ValueError("Ascend/TPU placement requires 8 or 64 chips")
    if arch in ("tsp", "cim_tsp"):
        return None if backbone else compact_full_stages(model, arch)
    c = load_model(model)
    if model == "llama3_70b":
        return uniform_plan(c["num_hidden_layers"], 1, hbm_chips)
    # Both placements keep four shards per expert and share ranks with attention.
    return uniform_stages(c, arch, pp=1, tp=hbm_chips, ep=hbm_chips // 4, etp=4, backbone=backbone)


def place(report, config, override=None, chip_budget=None):
    ids = [rank for stage in report["stages"] for rank in stage["chips"]]
    if len(set(ids)) != len(ids) or set(ids) != {c["chip_id"] for c in report["chips"]}:
        raise ValueError("Stage and chip inventories disagree")
    if chip_budget is not None and len(ids) > chip_budget:
        raise ValueError(f"Placement needs {len(ids)} active chips, budget is {chip_budget}")
    mapping, fabric_size = {}, len(ids)
    if config["family"] == "tsp":
        stages = report["stages"]
        if report["model"] == "deepseek_r1" and report["model_scope"] == "backbone":
            c = load_model("deepseek_r1")
            if stages == compact_tsp_stages(c, backbone=True):
                full = compact_tsp_stages(c)
                layers = simulated_layers(c, True)
                mapping = dict(zip(ids, (rank for i in layers for rank in full[i]["chips"]), strict=True))
                fabric_size = sum(len(stage["chips"]) for stage in full)
        elif (report["model"] == "llama3_70b" and report["model_scope"] == "full"
              and stages == compact_full_stages("llama3_70b", "tsp")):
            # Keep both endpoint groups together; align the first interior TP4 to a node.
            endpoints = stages[0]["chips"] + stages[-1]["chips"]
            node_size = config["layout"]["slots_per_node"]
            start = ceil(len(endpoints) / node_size) * node_size
            middle = [rank for stage in stages[1:-1] for rank in stage["chips"]]
            mapping = {rank: slot for slot, rank in enumerate(endpoints)}
            mapping.update((rank, slot) for slot, rank in enumerate(middle, start))
    if override is not None:
        mapping = {int(k): v for k, v in override.items()}
        if (set(mapping) != set(ids) or len(set(mapping.values())) != len(ids)
                or any(type(v) is not int or v < 0 for v in mapping.values())):
            raise ValueError("Physical map must give each rank one distinct nonnegative slot")
    highest = max(mapping.values(), default=-1) + 1
    if override is None:
        fabric = Fabric(config, max(fabric_size,highest))
        if mapping:
            mapping = {rank:fabric.order[index] for rank,index in mapping.items()}
    else:
        fabric = Fabric(config, fabric_size, physical_slots=highest)
        if fabric.spares.intersection(mapping.values()):
            raise ValueError("Physical map occupies a hot-spare node")
    if not mapping:
        mapping = dict(zip(ids, fabric.order))
    nodes = {slot // fabric.node_size for slot in mapping.values()}
    return fabric, mapping, dict(rank_to_slot=mapping, mapping_hash=digest(sorted(mapping.items())),
                                 active_chips=len(ids), allocated_groups=len(nodes),
                                 allocated_slots=(len(nodes)*fabric.node_size if fabric.family != "tpu"
                                                  else fabric.slots), **fabric.describe())


def communicating_ranks(events):
    return {r for e in events if len(e["participants"]) > 1 for r in e["participants"]}


def capacity(report, mapping, packet_bytes, participants, *, forwarding=None, endpoint_peaks=None):
    profiles = report["profiles"]
    limits = next(iter(profiles.values()))["capacity"]
    byte_limit, unit_limit = limits["capacity_bytes"], limits["unit_capacity_bytes"]
    rows = []
    for chip in report["chips"]:
        rank = chip["chip_id"]
        # Endpoint scratch and intermediate traffic can be live at the same time.
        scratch = 2 * packet_bytes if rank in participants else 0
        if endpoint_peaks:
            slot = mapping[rank]
            scratch = max(scratch,endpoint_peaks.get(f"tx_buffer:{slot}",0)+endpoint_peaks.get(f"rx_buffer:{slot}",0))
        transit = forwarding.get(mapping[rank], 0) if forwarding is not None else 0
        peak = chip["peak"]["required_bytes"] + scratch + transit
        unit_peaks = chip.get("unit_peak_bytes")
        if unit_limit and unit_peaks is None:
            keys = {v for step in chip["steps"] for v in step.values() if isinstance(v, str)}
            unit_peaks = list(map(max, zip(*(profiles[k]["capacity"]["unit_peak_bytes"] for k in keys))))
        # Independently bound each hemisphere as if it held all transit bytes.
        units = ([v + ceil(scratch/len(unit_peaks)) + transit for v in unit_peaks] if unit_limit else [])
        if peak > byte_limit or (units and max(units) > unit_limit):
            raise ValueError(f"Communication capacity exceeded at rank {rank}, physical slot {mapping[rank]}, "
                             f"node {chip['peak']['node']}: chip {peak}/{byte_limit}, units {units}/{unit_limit}")
        rows.append(dict(rank=rank, slot=mapping[rank], resident=chip["resident_bytes_per_unit"],
                         local_peak=chip["peak"], communication_scratch_bytes=scratch,
                         peak_bytes=peak, unit_peak_bytes=units))
        if forwarding is not None:
            rows[-1]["forwarding_reserve_bytes"] = transit
    transit_only = {}
    if forwarding is not None:
        active = set(mapping.values())
        transit_only = {slot: used for slot, used in forwarding.items() if slot not in active}
        for slot, used in transit_only.items():
            if used > byte_limit or (unit_limit and used > unit_limit):
                raise ValueError(f"Communication capacity exceeded at forwarding-only slot {slot}: {used} bytes")
    # Count only compulsory nonreplicated matrix coefficients and KV. Norms,
    # scales, padding, and temporary buffers are deliberately omitted in this bound.
    c = load_model(report["model"])
    h = c["hidden_size"]
    first, end = report["stages"][0]["layers"][0], report["stages"][-1]["layers"][1]
    layers = end-first
    if report["model"] == "llama3_70b":
        kv = h*c["num_key_value_heads"]//c["num_attention_heads"]
        weights = layers*(2*h*h + 2*h*kv + 3*h*c["intermediate_size"])
    else:
        moe = max(0, end-max(first, c["first_k_dense_replace"]))
        weights = 3*h*((layers-moe)*c["intermediate_size"] + moe*c["moe_intermediate_size"]*
                       (c["n_shared_experts"]+c["n_routed_experts"]))
        q_rank, kv_rank = c["q_lora_rank"], c["kv_lora_rank"]
        content, position, value = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        down = h * (q_rank + kv_rank + position)
        # q.content.up, q.pos.up, q.absorb, value.up and the output projection.
        per_head = q_rank * (content + position) + content * kv_rank + kv_rank * value + value * h
        weights += layers * (down + c["num_attention_heads"] * per_head)
    if report["model_scope"] == "full":
        weights += 2*h*c["vocab_size"]
    kv_bytes = report["step_totals"][0]["logical_kv_append_bytes"] * report["cache_capacity_tokens"]
    lower = (weights + kv_bytes + byte_limit - 1) // byte_limit
    if lower > len(rows):
        raise ValueError("Logical capacity lower bound exceeds feasible placement")
    tightest = max(rows, key=lambda r: max(r["peak_bytes"]/byte_limit,
                                          max(r["unit_peak_bytes"], default=0)/(unit_limit or 1)))
    result = dict(level=limits["level"], chip_capacity_bytes=byte_limit, unit_capacity_bytes=unit_limit,
                rank_peaks=rows, tightest_rank=tightest["rank"],
                peak_utilization=max(tightest["peak_bytes"]/byte_limit,
                                     max(tightest["unit_peak_bytes"], default=0)/(unit_limit or 1)),
                logical_weight_lower_bound_bytes=weights, logical_kv_bytes=kv_bytes,
                minimum=dict(lower=lower, aggregate_lower=lower, upper=len(rows),
                             lower_bound_method="compulsory_weights_and_logical_kv",
                             global_minimum=lower if lower == len(rows) else None),
                weight_supply="preloaded resident, local HBM services in compute profiles" if
                limits["level"] == "HBM" else "preloaded on-chip MEM, no paging",
                scratch_policy="reserve at least one TX and RX packet; TSP also checks the sum of observed directional peaks",
                dtypes="INT8 matrix weights and KV, FP32 norms/scales; communication dtype on each event")
    if forwarding is not None:
        peak_slot = max(forwarding, key=forwarding.get, default=None)
        result.update(forwarding_only_slots=transit_only, forwarding_capacity_status="checked",
                      tightest_slot=tightest["slot"],
                      forwarding_peak_bytes=forwarding.get(peak_slot, 0),
                      forwarding_policy="add per-slot peak reservation to model and endpoint peaks; "
                                        "charge the entire transit reservation against each hemisphere limit")
        if transit_only:
            slot = max(transit_only, key=transit_only.get)
            utilization = max(transit_only[slot]/byte_limit, transit_only[slot]/(unit_limit or byte_limit))
            if utilization > result["peak_utilization"]:
                result.update(peak_utilization=utilization, tightest_rank=None, tightest_slot=slot)
    return result


def replay_capacity(report, mapping, fabric, events, run):
    tsp = fabric.family == "tsp"
    peaks = run["forwarding_fifo_peak_bytes"] if tsp else None
    cap = capacity(report, mapping, fabric.config["parameters"]["packet_bytes"]["value"],
                   communicating_ranks(events), forwarding=peaks, endpoint_peaks=run["endpoint_buffer_peaks"] if tsp else None)
    if tsp and peaks is None:
        cap.update(forwarding_capacity_status="missing_timing", peak_utilization=None)
        cap["minimum"].update(upper=None, global_minimum=None, status="missing_timing")
    return cap


def llama_resident_lower_bound(config, request, kernels, *, backbone=False):
    """Minimize active ranks over contiguous PP cuts using compulsory per-hemisphere bytes."""
    profiles = ModelProfiles(kernels, config, request)
    final_length = request.effective_lengths(config)[-1]
    layers = config["num_hidden_layers"]
    roles = {(False, False): "decoder_only", (True, False): "with_embedding",
             (False, True): "with_head", (True, True): "with_both"}
    max_tp = min(config["num_attention_heads"], config["intermediate_size"], config["vocab_size"])
    table = []
    for tp in range(1, max_tp + 1):
        limits = dict.fromkeys(roles.values(), layers)
        hidden_widths = widths(config["hidden_size"], tp)
        vocab_widths = widths(config["vocab_size"], tp)
        for rank, layout in enumerate(tp_layout(config, range(tp))):
            block = profiles.shapes(*profiles.block_shape(tp, layout), final_length)
            embedding = profiles.shapes("embedding", hidden_widths[rank])
            head = profiles.shapes("head", vocab_widths[rank], rank == 0, False)
            for weight, kv, rope, emb, out in zip(resident(block, "weight"), resident(block, "kv_cache"),
                    resident(block, "rope_table"), resident(embedding, "weight"), resident(head, "weight"), strict=True):
                for (first, last), role in roles.items():
                    room = kernels.capacity - rope - (emb if first else 0) - (out if last else 0)
                    limits[role] = min(limits[role], max(0, room // (weight + kv)))
        table.append(dict(tp=tp, **limits))
        profiles.shapes.cache_clear()

    # Each disjoint stage costs its TP width. Try every preceding stage boundary.
    best = [0]
    for end in range(1, layers + 1):
        candidates = []
        for start, prefix_cost in enumerate(best):
            role = "decoder_only" if backbone else roles[start == 0, end == layers]
            for row in table:  # Ascending TP, so the first fit costs the fewest chips.
                if row[role] >= end - start:
                    candidates.append(prefix_cost + row["tp"])
                    break
        best.append(min(candidates, default=float("inf")))
    if best[-1] == float("inf"):
        raise ValueError("No LLaMA partition fits the compulsory resident inventory")
    return dict(lower=best[-1], max_layers_by_tp=table, prefix_lower_bounds=best)


def resident_partition_proof(model, config, request, kernels, *, backbone):
    if model == "llama3_70b":
        return llama_resident_lower_bound(config, request, kernels, backbone=backbone)
    return resident_lower_bound(config, request, kernels.arch, kernels.spec, backbone=backbone)


def search_placements(report, config, result, simulate, hardware, budget, *, current_inputs=False):
    """Tighten resident capacity bounds, then search remaining balanced placements."""
    bounds = result["minimum"]
    if bounds["upper"] is None:
        return
    model = report["model"]
    bb = report["model_scope"] == "backbone"
    # Imported reports can contain custom hardware, execution overrides or tile
    # searches. Only claim alternative capacity results under matching conditions.
    kernels = DecoderKernels(report["architecture"], hardware, "count")
    resolved = model_configuration(kernels, report["configuration"]["routing"])
    auto_tile = "tile_search" in report
    if resolved != report["configuration"] or (auto_tile and not current_inputs):
        bounds.update(status="input_configuration_only",
                      reason="alternate layouts require identical hardware, execution and tile strategy")
        return
    c = load_model(model)
    request = DecodeRequest(**report["request"])
    if (current_inputs and config["family"] == "tsp"
            and request == DecodeRequest.for_model(model, 1, None, 2)):
        proof = resident_partition_proof(model, c, request, kernels, backbone=bb)
        if proof is not None:
            bounds["resident_partition_proof"] = proof
            bounds["lower_bound_method"] = "aggregate_and_resident_partition"
            bounds["lower"] = max(bounds["lower"], proof["lower"])
            if bounds["lower"] > bounds["upper"]:
                raise ValueError("Resident partition lower bound exceeds replayed feasible placement")
            if bounds["lower"] == bounds["upper"]:
                bounds.update(global_minimum=bounds["lower"], policy_minimum=bounds["lower"], status="complete",
                              policy="resident weights and KV, contiguous PP and balanced per-group sharding",
                              candidate_count=0, candidate_budget=budget, tried=[])
                return
    layers = report["stages"][-1]["layers"][1] - report["stages"][0]["layers"][0]
    degrees = [1,2,4,8,16,32,64,128,256]
    candidates = []
    for pp in range(1, layers+1):
        for tp in (v for v in degrees if v <= c["num_attention_heads"]):
            for ep, etp in (product(degrees, degrees) if model == "deepseek_r1" else [(1,1)]):
                if model == "deepseek_r1":
                    if ep > c["n_routed_experts"] or etp > c["moe_intermediate_size"]:
                        continue
                    # Only stages overlapping an MoE layer need the expert slots.
                    dense_pp = 0 if bb else sum((i+1)*(layers//pp)+min(i+1,layers%pp)
                                                 <= c["first_k_dense_replace"] for i in range(pp))
                    count = dense_pp*tp + (pp-dense_pp)*max(tp,ep*etp)
                else:
                    count = pp*tp
                if bounds["lower"] <= count < bounds["upper"]:
                    candidates.append((count,pp,tp,ep,etp))
    candidates.sort()
    history = []
    best = bounds["upper"]
    for n, pp, tp, ep, etp in candidates[:budget]:
        args = dict(pp=pp, tp=tp)
        if model == "deepseek_r1":
            args.update(ep=ep, etp=etp, routing=report["configuration"]["routing"])
        try:
            tsp = config["family"] == "tsp"
            trial = simulate(request, report["architecture"], hardware, auto_tile=auto_tile,
                             mode="timing" if tsp or auto_tile else "count", backbone=bb, **args)
            if len(trial["chips"]) != n:
                raise ValueError("Candidate inventory count mismatch")
            fabric, mapping, _ = place(trial, config)
            events = trial["communication_events"]
            if tsp:
                run = Replay(trial, events, fabric, mapping).run(lambda _: None)
                replay_capacity(trial, mapping, fabric, events, run)
            else:
                capacity(trial, mapping, config["parameters"]["packet_bytes"]["value"], communicating_ranks(events))
        except BlockCapacityError as exc:
            history.append(dict(chips=n, degrees=args, rejected=exc.to_dict()))
            continue
        except ValueError as exc:
            if "Communication capacity exceeded" not in str(exc):
                raise
            history.append(dict(chips=n, degrees=args, rejected=str(exc)))
            continue
        best = n
        history.append(dict(chips=n, degrees=args, feasible=True))
        break
    exhausted = len(history) == len(candidates) or best < bounds["upper"]
    bounds.update(upper=best, global_minimum=best if best == bounds["lower"] else None,
                  policy="input placement plus balanced PP and uniform power-of-two TP/EP/ETP up to 256",
                  candidate_count=len(candidates), candidate_budget=budget, tried=history,
                  policy_minimum=best if exhausted else None, status="complete" if exhausted else "bounded")
