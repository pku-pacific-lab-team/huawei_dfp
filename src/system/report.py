"""Validate paired model ledgers and publish a self-contained system case."""
from collections import Counter
from copy import deepcopy
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..models.config import DecodeRequest, load_model
from ..models.deepseek_placement import route_table
from ..models.deepseek_schedule import schedule_with_graphs
from ..models.llama_schedule import model_schedule

from ..runtime.model_chart import ARCHITECTURES, MODELS, system_latency_charts, system_latency_svg
from .energy import LinkTraffic, summarize_system_energy
from .placement import place, replay_capacity, search_placements
from .replay import Replay
from .spread import SCENARIOS, SEEDS, replay_scenarios, sample_times, scenario_times, statistics
from .topology import digest


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def snapshot(root):
    sources = []
    for folder in ("configs", "scripts", "src", "tests"):
        for path in (root / folder).rglob("*"):
            if path.suffix in (".py", ".json") and "__pycache__" not in path.parts and path.is_file():
                content = path.read_bytes().replace(b"\r\n", b"\n")
                sources.append((path.relative_to(root).as_posix(), sha256(content).hexdigest()))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, encoding="utf-8").strip()
    return dict(commit=git("rev-parse","HEAD"), dirty=bool(git("status","--porcelain")),
                source_sha256=digest(sorted(sources)))


def check_pair(r, network, arch, model, scope):
    for k in ("schema_version","architecture","model","source","request","mode","model_scope","configuration","stages"):
        if r[k] != network[k]:
            raise ValueError(f"Compute and communication disagree on {k}")
    if (r["architecture"],r["model"],r["mode"],r["model_scope"]) != (arch,model,"timing",scope):
        raise ValueError("Model report does not match requested case")
    # Rebuild the transfer contracts using the saved rank profiles and the same
    # operator/placement rules that generated the computation. No kernels run here.
    config = load_model(model)
    request = DecodeRequest(**r["request"])
    backbone = scope == "backbone"
    if model == "llama3_70b":
        schedule, contracts = model_schedule(config, request, r["stages"], r["chips"], r["profiles"],
                                             backbone=backbone)
    else:
        inventory = {chip["chip_id"]: chip for chip in r["chips"]}
        profiles = {key: SimpleNamespace(nodes=p["nodes"], tensors=p["tensors"])
                    for key, p in r["profiles"].items()}

        def saved_graph(chip, step, invocation, _shape):
            return profiles[chip["steps"][step]["runs"][invocation]]

        routes = route_table(config, request, r["configuration"]["routing"], backbone=backbone)
        schedule, contracts, _ = schedule_with_graphs(config, request, r["stages"], inventory,
                                                      saved_graph, routes, backbone=backbone)

    def check_records(records, expected, label):
        lookup = {record["id"]: record for record in records}
        if len(lookup) != len(records) or lookup.keys() != {item["id"] for item in expected}:
            raise ValueError(f"{label} IDs disagree with the computation")
        for item in expected:
            record = lookup[item["id"]]
            for field, value in item.items():
                if field in ("depends_on", "producers", "consumers"):
                    matches = set(record[field]) == set(value)
                else:
                    matches = field in record and record[field] == value
                if not matches:
                    raise ValueError(f"{label} {item['id']}: {field} disagrees with the computation")

    check_records(r["schedule"], schedule, "DAG node")
    seen = set()
    for node in r["schedule"]:
        if not seen.issuperset(node["depends_on"]):
            raise ValueError(f"Unresolved DAG dependency at {node['id']}")
        seen.add(node["id"])
    check_records(network["events"], contracts, "Communication event")
    return contracts


def publish_case(folder, pair, config, provenance, arch, model, scope, *,
                 mapping=None, chip_budget=None, search_budget=0, simulate=None, hardware=None,
                 latency_only=False):
    paths = (pair, pair.with_suffix(".communication.json"))
    r, network = (json.loads(p.read_bytes()) for p in paths)
    events = check_pair(r, network, arch, model, scope)
    fabric, rank_map, placement = place(r, config, mapping, chip_budget)
    replay = Replay(r, events, fabric, rank_map)
    link_traffic = None if latency_only else LinkTraffic(fabric, rank_map)
    folder.mkdir(parents=True, exist_ok=True)
    action_file = folder/"actions.jsonl"
    with action_file.open("w", encoding="utf-8", newline="\n") as stream:
        def write(row):
            if link_traffic is not None:
                link_traffic.record(row)
            stream.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
        run = replay.run(write)
    del replay
    cap = replay_capacity(r, rank_map, fabric, events, run)
    if search_budget > 0 or not latency_only:
        search_placements(r, config, cap, simulate, hardware, search_budget,
                          current_inputs=provenance["input_origin"] == "generated_in_same_worktree")
    ns = run["system_ns"]
    steps = r["request"]["decode_steps"]
    clock = run["clock_hz"]
    pure = run["zero_network_cycles"]*1e9/clock if clock else None
    used_links = {}
    nominal_bound_ns = 0.
    for key,value in run["resources"].items():
        if key.startswith("link:"):
            index = int(key.split(":")[1])
            a,b,kind,pool,_ = fabric.links[index//2]
            rate = config["bandwidth"][kind]["value"]
            bound = value["payload_bytes"]/rate if rate else None
            if bound is None:
                nominal_bound_ns = None
            elif nominal_bound_ns is not None:
                nominal_bound_ns = max(nominal_bound_ns,bound)
            used_links[key] = dict(source=b if index%2 else a, destination=a if index%2 else b,
                                   medium=kind, shared_pool=pool, nominal_serialization_ns=bound, **value)
    resources = run.pop("resources")
    totals = Counter(run["totals"])
    row = dict(architecture=arch, model=model, scope=scope, auto_tile="tile_search" in r, active_chips=len(rank_map),
               minimum_active_chips=cap["minimum"]["global_minimum"],
               allocated_slots=placement["allocated_slots"], installed_slots=fabric.slots,
               compute_us_per_step=pure/steps/1000 if pure is not None else None,
               system_us_per_step=ns/steps/1000 if ns is not None else None,
               added_us_per_step=(ns-pure)/steps/1000 if ns is not None else None,
               steps_per_second=steps*1e9/ns if ns else None,
               endpoint_tx_bytes=totals["endpoint_tx_bytes"], hop_payload_bytes=totals["hop_payload_bytes"],
               peak_link_utilization=(max((v["busy_ns"] for v in used_links.values()),default=0)/ns
                                      if ns else None),
               peak_memory_utilization=cap["peak_utilization"], timing_status=run["timing_status"])
    accounting = dict(endpoint_read_bytes=totals["endpoint_tx_bytes"],
                      endpoint_write_bytes=totals["endpoint_tx_bytes"], int32_adds=totals["int32_adds"],
                      reduction_read_bytes=8*totals["int32_adds"], reduction_write_bytes=4*totals["int32_adds"],
                      link_payload_byte_hops=totals["hop_payload_bytes"], area_mm2=None, area_basis="installed_slots")
    if fabric.family == "tsp":
        transit = totals["hop_payload_bytes"]-totals["endpoint_tx_bytes"]
        accounting.update(transit_sram_read_bytes=transit,transit_sram_write_bytes=transit,
                          c2c_frame_byte_hops=run["frame_byte_hops"])
    if latency_only:
        energy = None
        row["comm_overhead_fraction"] = (ns - pure) / ns if ns and pure is not None else None
    else:
        energy = summarize_system_energy(r, accounting, link_traffic, cap["level"], ns, active_chips=len(rank_map))
        communication = energy["communication"]
        static = energy["static"]
        ee = energy["energy_efficiency"]
        accounting.update(energy_joules=communication["modeled_energy_joules"],
                          coefficient_status=communication["status"])
        row.update(chip_energy_joules=energy["chip"]["modeled_energy_joules"],
                   communication_energy_joules=communication["modeled_energy_joules"],
                   dynamic_energy_joules=energy["dynamic_energy_joules"],
                   onchip_leakage_joules=static["onchip_leakage_joules"],
                   modeled_energy_joules=energy["modeled_energy_joules"],
                   dynamic_energy_joules_per_token=energy["dynamic_energy_joules_per_token"],
                   modeled_energy_joules_per_token=energy["modeled_energy_joules_per_token"],
                   average_dynamic_power_w=energy["average_dynamic_power_w"],
                   average_modeled_power_w=energy["average_modeled_power_w"],
                   effective_tops_per_w_dynamic=ee["dynamic_tops_per_w"],
                   effective_tops_per_w_total=ee["total_tops_per_w"],
                   energy_status=energy["status"])
    case = dict(schema_version=2, summary=row, request=r["request"], placement=placement, stages=r["stages"],
                capacity=cap, network=config, compute_and_network=run, directed_links=used_links,
                shared_and_endpoint_resources={k:v for k,v in resources.items() if not k.startswith("link:")},
                event_kinds=dict(Counter(e["kind"] for e in events)), action_counts=accounting, energy=energy,
                nominal_network_lower_bound_ns=nominal_bound_ns,
                nominal_bound_basis="maximum directed-link payload / nominal directional bandwidth",
                external_selection="outside timing" if scope=="full" else "hidden-state output",
                provenance=dict(**provenance, architecture=arch, model=model, command=sys.argv,
                                inputs=[dict(path=(str(p) if provenance["input_origin"].startswith("external")
                                                   else "inputs/"+p.name), sha256=sha(p)) for p in paths],
                                network_sha256=digest(config), logical_events_sha256=digest(events),
                                actions_sha256=sha(action_file)))
    if ns is not None:
        case["timing_sensitivity"] = []
        for name,factor in (("lower_service",0.75),("higher_service",1.25)):
            trial_config = deepcopy(config)
            params = trial_config["parameters"]
            if fabric.family == "tsp":
                # Preserve source-backed framing and the port rate. The 722 ns/hop
                # paper example has different conditions; use it only as a scenario.
                if factor < 1:
                    params["flight_ns"]["value"] += 122
                params["sram_direction_gbps"]["value"] *= factor
            else:
                params["efficiency"]["value"] = min(1,params["efficiency"]["value"]*factor)
                params["flight_ns"]["value"] /= factor
                params["startup_ns"]["value"] /= factor
            params["reduce_adds_ns"]["value"] *= factor
            if fabric.family == "tpu":
                window = params["credit_window_bytes"]["value"]
                params["credit_window_bytes"]["value"] = max(params["packet_bytes"]["value"],
                    window//2 if factor < 1 else window*2)
            # Same physical wiring, rank map, and fixed expert assignments.
            trial_fabric, _, _ = place(r,trial_config,rank_map)
            trial = Replay(r,events,trial_fabric,rank_map).run(lambda _:None)
            item = dict(scenario=name, system_us_per_step=trial["system_ns"]/steps/1000,
                        changed_parameters={k:p["value"] for k,p in params.items() if p!=config["parameters"][k]})
            try:
                item["peak_memory_utilization"] = replay_capacity(r,rank_map,trial_fabric,events,trial)["peak_utilization"]
            except ValueError as exc:
                item.update(system_us_per_step=None, capacity_error=str(exc))
            case["timing_sensitivity"].append(item)
    if model == "deepseek_r1" and provenance["input_origin"] == "generated_in_same_worktree":
        print(f"{arch} | {scope} | replaying four route scenarios x four seeds", flush=True)
        case["route_scenarios"] = replay_scenarios(r, fabric, rank_map, simulate, hardware)
    samples = case.get("route_scenarios", [])
    row["route_sample_count"] = len(samples)
    times = scenario_times(samples) if samples else {}
    for name in SCENARIOS:
        stats = statistics(times[name]) if name in times else {}
        for k in ("mean", "min", "max"):
            row[f"{name}_{k}_us_per_step"] = stats.get(k)
    (folder/"system.json").write_text(json.dumps(case, ensure_ascii=False,separators=(",",":"),
                                                allow_nan=False)+"\n",encoding="utf-8")
    return row


def summarize(folder, rows, *, auto_tile=None):
    with (folder/"summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    chart_rows = [dict(row, auto_tile=row.get("auto_tile", auto_tile)) for row in pooled_route_rows(rows)]
    svg = system_latency_svg(chart_rows, run_ids=[folder.name])
    (folder/"latency.svg").write_text(svg, encoding="utf-8")


def pooled_route_rows(rows):
    """Each scenario has four seeds; its mean carries one quarter of the bar weight."""
    plotted = []
    for row in rows:
        if row.get("route_sample_count"):
            if row["route_sample_count"] != len(SCENARIOS) * len(SEEDS):
                raise ValueError("Cannot pool incomplete DeepSeek route samples")
            scenario_means = [row[f"{name}_mean_us_per_step"] for name in SCENARIOS]
            row = dict(row, system_us_per_step=statistics(scenario_means)["mean"])
        plotted.append(row)
    return plotted


def scenario_comparison(bb, full, interval, layers, runs):
    factor = layers["deepseek_r1"][1] / layers["deepseek_r1"][0]
    results = {}
    all_ratios = []
    for name in SCENARIOS:
        cases = {}
        for arch in ARCHITECTURES:
            seeds = []
            for index, ref in enumerate(full["tsp"]):
                if ref["scenario"] != name:
                    continue
                f, b = full[arch][index], bb[arch][index]
                subset = [r for r in ref["trace"] if interval[0] <= r["layer"] < interval[1]]
                if ref["trace"] != f["trace"] or b["trace"] != subset:
                    raise ValueError(f"Unpaired route traces in {arch}/{name}")
                fv, bv = f["system_us_per_step"], b["system_us_per_step"]
                ev = bv * factor if bv is not None else None
                delta = ev-fv if ev is not None and fv is not None else None
                seeds.append(dict(seed=f["seed"], backbone=bv, full=fv, extrapolated=ev,
                                  paired_delta=delta, paired_error_percent=100*delta/fv if delta is not None else None))
            cases[arch] = dict(by_seed=seeds, **{k: statistics([s[k] for s in seeds])
                                                for k in ("backbone","full","extrapolated","paired_delta","paired_error_percent")})
        speedups = {}
        for scope in ("backbone","full"):
            native, cim = cases["tsp"], cases["tsp_cim"]
            a, b = native[scope]["mean"], cim[scope]["mean"]
            ratios = [x[scope]/y[scope] if x[scope] is not None and y[scope] is not None else None
                      for x,y in zip(native["by_seed"], cim["by_seed"])]
            speedups[scope] = dict(ratio_of_mean_latencies=a/b if a is not None and b is not None else None,
                                   by_seed=ratios, minimum=statistics(ratios)["min"])
            if scope == "full":
                all_ratios.extend(ratios)
        results[name] = dict(cases=cases, tsp_over_cim=speedups)
    return dict(backbone_run=runs[0], full_run=runs[1], time_unit="us/step", model="deepseek_r1",
                seeds=SEEDS, scenarios=results, minimum_full_paired_speedup=statistics(all_ratios)["min"])


def _chart_matrix(folder, scope):
    rows, settings, layers, samples, scenarios = [], {}, {}, {}, {}
    source = None
    acceptance = folder / "acceptance.json"
    audit = json.loads(acceptance.read_bytes()) if acceptance.is_file() else None
    if audit is not None and (audit["run_id"] != folder.name or audit["scope"] != scope or not audit["passed"]):
        raise ValueError(f"Matrix did not pass acceptance for {scope}: {folder}")
    for arch in ARCHITECTURES:
        for model in MODELS:
            path = folder / arch / model / "system.json"
            if audit is not None and sha(path) != audit["cases"][f"{arch}/{model}"]["system_sha256"]:
                raise ValueError(f"Changed case since acceptance: {path}")
            case = json.loads(path.read_bytes())
            DecodeRequest(**case["request"])
            summary, provenance = case["summary"], case["provenance"]
            fingerprint = provenance["source_sha256"]
            if not fingerprint or (source is not None and source != fingerprint):
                raise ValueError(f"Inconsistent simulator source in {folder}")
            source = fingerprint
            if (summary["scope"], summary["architecture"], summary["model"]) != (scope, arch, model):
                raise ValueError(f"Unexpected case in {folder}: expected {scope}/{arch}/{model}")
            intervals = [stage["layers"] for stage in case["stages"]]
            start, end = intervals[0][0], intervals[-1][1]
            if (any(hi <= lo for lo, hi in intervals) or
                    any(a[1] != b[0] for a,b in zip(intervals, intervals[1:])) or
                    layers.setdefault(model, (start, end)) != (start, end)):
                raise ValueError(f"Inconsistent decoder layer coverage for {model} in {folder}")
            # Hardware, execution settings and routing are in the original compute
            # report. Stage placement is allowed to change between the two scopes.
            ref = provenance["inputs"][0]
            path = folder / ref["path"]
            if sha(path) != ref["sha256"]:
                raise ValueError(f"Changed computation input: {path}")
            compute = json.loads(path.read_bytes())
            auto_tile = "tile_search" in compute
            if summary.get("auto_tile", auto_tile) != auto_tile:
                raise ValueError(f"Tiling mode differs from computation input: {path}")
            settings[arch, model] = (source, case["request"], provenance["network_sha256"],
                                     compute["source"], compute["configuration"], auto_tile)
            if "route_scenarios" in case:
                records = case["route_scenarios"]
                times = scenario_times(records)
                for name, values in times.items():
                    if any(summary[f"{name}_{k}_us_per_step"] != v for k,v in statistics(values).items()):
                        raise ValueError("Route scenario summary differs from individual seeds")
                scenarios[arch] = records
            elif "spread_offsets" in case:
                times = sample_times(case["spread_offsets"], summary["system_us_per_step"])
                samples[arch, model] = times
                summary = dict(summary, system_us_per_step=statistics(times)["mean"], spread_sample_count=len(times))
            rows.append(dict(summary, auto_tile=auto_tile))
    if samples and set(samples) != {(a, "deepseek_r1") for a in ARCHITECTURES}:
        raise ValueError("Incomplete spread sweep across architectures")
    if scenarios and (set(scenarios) != set(ARCHITECTURES) or samples):
        raise ValueError("Incomplete scenario sweep across architectures")
    return rows, settings, layers, samples, scenarios


def plot_system_matrices(output, backbone_folder, full_folder):
    backbone, bb_settings, bb_layers, bb_samples, bb_scenarios = _chart_matrix(backbone_folder, "backbone")
    full, full_settings, full_layers, full_samples, full_scenarios = _chart_matrix(full_folder, "full")
    if bb_samples.keys() != full_samples.keys() or bb_scenarios.keys() != full_scenarios.keys():
        raise ValueError("Cannot pair a spread sweep with a single-route matrix")
    for key in bb_settings:
        if bb_settings[key] != full_settings[key]:
            raise ValueError(f"Incompatible request, network, compute settings or simulator source for {'/'.join(key)}")
    layers = {}
    for model in MODELS:
        bb_start, bb_end = bb_layers[model]
        start, end = full_layers[model]
        if not start <= bb_start < bb_end <= end:
            raise ValueError(f"Backbone layer interval outside full decoder for {model}")
        layers[model] = bb_end - bb_start, end - start
    paired = {}
    backbone = pooled_route_rows(backbone)
    full = pooled_route_rows(full)
    runs = [backbone_folder.name, full_folder.name]
    for key, bb_times in bb_samples.items():
        arch, model = key
        sampled, total = layers[model]
        extrapolated = [None if t is None else t * total / sampled for t in bb_times]
        full_times = full_samples[key]
        delta = [None if b is None or f is None else b-f for b, f in zip(extrapolated, full_times)]
        bias = [None if d is None or f is None else 100*d/f for d, f in zip(delta, full_times)]
        series = dict(backbone=bb_times, full=full_times, extrapolated=extrapolated,
                      paired_delta=delta, paired_error_percent=bias)
        paired[arch] = {name: statistics(times) for name, times in series.items()}
        paired[arch]["by_offset"] = [dict(offset=i, **{name: times[i] for name,times in series.items()})
                                     for i in range(len(bb_times))]
    charts = system_latency_charts(backbone, full, layers, runs)
    if full_scenarios:
        data = scenario_comparison(bb_scenarios, full_scenarios, bb_layers["deepseek_r1"], layers, runs)
        return publish_charts(output, charts, "route_scenario_comparison.json", data)
    data = (dict(backbone_run=runs[0], full_run=runs[1], model="deepseek_r1", time_unit="us/step",
                 offsets=list(range(16)), weighting="equal", cases=paired) if paired else None)
    return publish_charts(output, charts, "spread_comparison.json", data)


def publish_charts(output, charts, report_name, data):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        if data is not None:
            (Path(scratch)/report_name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        for name, svg in charts.items():
            (Path(scratch) / name).write_text(svg, encoding="utf-8")
        for name in charts:
            (Path(scratch) / name).replace(output / name)
        for name in ("spread_comparison.json", "route_scenario_comparison.json"):
            if name == report_name and data is not None:
                (Path(scratch)/name).replace(output/name)
            else:
                (output/name).unlink(missing_ok=True)
    return [output / name for name in charts]
