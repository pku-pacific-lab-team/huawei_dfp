"""Paired DeepSeek route sensitivity at fixed placement and request."""
from math import isfinite
from random import Random
from statistics import fmean

from ..models.config import DecodeRequest, load_model
from ..models.deepseek_placement import compact_tsp_stages, route_table
from .placement import place, replay_capacity
from .replay import Replay
from .topology import load_config


def spread_rows():
    c = load_model("deepseek_r1")
    request = DecodeRequest.for_model("deepseek_r1", 1, None, 1)
    base = next(iter(route_table(c, request, "spread", backbone=True).values())).assignments[0]
    # In R1 there are 16 equally spaced offsets before the second pick leaves its group.
    return [[expert + offset for expert in base] for offset in range(16)]


SCENARIOS = {
    "concentrated_low": "集中 · 低跨架", "concentrated_high": "集中 · 高跨架",
    "dispersed_low": "分散 · 低跨架", "dispersed_high": "分散 · 高跨架",
}
SEEDS = (0, 1, 2, 3)


def reference_placement(report, config, mapping):
    """Classify all architectures' common workload on the TSP reference racks."""
    if config["family"] == "tsp":
        return report["stages"], mapping, config["layout"]
    c = load_model("deepseek_r1")
    stages = compact_tsp_stages(c)
    reference = dict(model="deepseek_r1", model_scope="full", stages=stages,
                     chips=[{"chip_id": rank} for stage in stages for rank in stage["chips"]])
    cfg = load_config("tsp")
    _, slots, _ = place(reference, cfg)
    return stages, slots, cfg["layout"]


def scenario_design(report, config, mapping):
    c = load_model("deepseek_r1")
    stages, slots, layout = reference_placement(report, config, mapping)
    rack_size = layout["slots_per_node"] * layout["nodes_per_rack"]
    start = max(report["stages"][0]["layers"][0], c["first_k_dense_replace"])
    end = report["stages"][-1]["layers"][1]
    samples = {(name, seed): dict(scenario=name, seed=seed, trace=[], reference_cross_rack_bytes=0,
                                  reference_groups_total=0) for name in SCENARIOS for seed in SEEDS}
    width = c["n_routed_experts"] // c["n_group"]
    for stage in stages:
        for layer in range(max(start, stage["layers"][0]), min(end, stage["layers"][1])):
            root_rack = slots[stage["attention_chips"][0]] // rack_size
            owners = stage["expert_owners"]
            # One INT8 dispatch per destination and one FP32 return from the leader.
            costs = [c["hidden_size"] * (sum(slots[d] // rack_size != root_rack for d in group)
                                        + 4 * (slots[group[0]] // rack_size != root_rack))
                     for group in stage["expert_groups"]]
            for step in range(report["request"]["decode_steps"]):
                rng = Random(f"issue6-candidates-v1/{layer}/{step}")
                pool = []
                for _ in range(512):
                    logical = rng.sample(range(c["n_group"]), c["topk_group"])
                    picks = rng.sample(range(width * len(logical)), c["num_experts_per_tok"])
                    row = [logical[i // width] * width + i % width for i in picks]
                    groups = [owners[e] for e in row]
                    pool.append((len(set(groups)), sum(costs[g] for g in groups), row))
                for concentration in ("concentrated", "dispersed"):
                    # The compact TSP plan has seven groups. Fallback to the
                    # observed extreme for custom placements with fewer groups.
                    if concentration == "concentrated":
                        limit = max(3, min(item[0] for item in pool))
                        group_pool = [item for item in pool if item[0] <= limit]
                    else:
                        limit = min(5, max(item[0] for item in pool))
                        group_pool = [item for item in pool if item[0] >= limit]
                    ordered = sorted(group_pool, key=lambda item: item[1])
                    tail = max(1, len(ordered) // 4)
                    for traffic, candidates in (("low", ordered[:tail]), ("high", ordered[-tail:])):
                        name = f"{concentration}_{traffic}"
                        for seed in SEEDS:
                            selector = Random(f"issue6-select-v1/{name}/{seed}/{layer}/{step}")
                            count, cost, row = selector.choice(candidates)
                            sample = samples[name, seed]
                            sample["trace"].append(dict(step=step, layer=layer, experts=row))
                            sample["reference_groups_total"] += count
                            sample["reference_cross_rack_bytes"] += cost
    return list(samples.values())


def replay_scenarios(report, fabric, mapping, simulate, hardware):
    request = DecodeRequest(**report["request"])
    samples = scenario_design(report, fabric.config, mapping)
    for sample in samples:
        trace = sample["trace"]
        overrides = [dict(step=r["step"], layer=r["layer"], assignments=[r["experts"]]) for r in trace]
        trial = simulate(request, report["architecture"], hardware, stages=report["stages"],
                         routing=dict(assignments=overrides[0]["assignments"], overrides=overrides),
                         backbone=report["model_scope"] == "backbone", auto_tile="tile_search" in report)
        expected = {f"step.{r['step']}/layer.{r['layer']}": [r["experts"]] for r in trace}
        if expected != {k: entry["assignments"] for k, entry in trial["routing"].items()}:
            raise ValueError("Route trace differs from simulated expert assignments")
        events = trial["communication_events"]
        if fabric.family == "tsp":
            rack_size = fabric.node_size * fabric.config["layout"]["nodes_per_rack"]
            measured = sum(e["logical_tensor_bytes"] for e in events
                           if e["kind"] in ("ep_dispatch", "ep_return") and e["expert"] != "shared"
                           for d in e["deliveries"] if mapping[d["source"]] // rack_size !=
                           mapping[d["destination"]] // rack_size)
            if measured != sample["reference_cross_rack_bytes"]:
                raise ValueError("Cross-rack classification disagrees with simulated expert deliveries")
        run = Replay(trial, events, fabric, mapping).run(lambda _: None)
        replay_capacity(trial, mapping, fabric, events, run)
        ns = run["system_ns"]
        sample["system_us_per_step"] = None if ns is None else ns / request.decode_steps / 1000
        del trial, events, run
    return samples


def sample_times(samples, default_us):
    rows = spread_rows()
    if len(samples) != len(rows) or any(
            (sample["offset"], sample["experts"]) != (i, row)
            for i, (sample, row) in enumerate(zip(samples, rows))):
        raise ValueError("Incomplete or mismatched DeepSeek spread offsets")
    times = [sample["system_us_per_step"] for sample in samples]
    if times[0] != default_us or any(t is not None and (not isfinite(t) or t <= 0) for t in times):
        raise ValueError("Invalid spread time or disagreement with the offset-zero ledger")
    return times


def statistics(values):
    if any(v is None for v in values):
        return dict(mean=None, min=None, max=None)
    return dict(mean=fmean(values), min=min(values), max=max(values))


def scenario_times(samples):
    if [(s["scenario"], s["seed"]) for s in samples] != [(n, i) for n in SCENARIOS for i in SEEDS]:
        raise ValueError("Incomplete or unordered DeepSeek route scenarios")
    result = {}
    for name in SCENARIOS:
        times = [s["system_us_per_step"] for s in samples if s["scenario"] == name]
        if any(t is not None and (not isfinite(t) or t <= 0) for t in times):
            raise ValueError("Invalid route scenario latency")
        result[name] = times
    return result
