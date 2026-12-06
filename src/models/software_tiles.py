"""Bounded software-tile candidates, scored by the native timing kernels."""
from ..core.tpu.cmem import make_cmem_plan
from ..core.tpu.tiling import make_plan
from ..operators.primitives import Gemm
from .block_graph import BlockCapacityError
from .decoder_kernels import TPUGemmChoice


def _tpu_candidates(kernels, calls, base, candidates, limits):
    for k_factor in (1, 2, 4, 8, 16):
        for n_factor in (1, 2):
            candidates.append((base[0], min(limits[1], k_factor * base[1]),
                               min(limits[2], n_factor * base[2])))
    # Uneven core shards can clip or fall back differently. A request is
    # redundant only if every local GEMM gets the same native plan.
    workloads = [Gemm(*c.args).to_workload() for c in sorted(calls, key=lambda c: c.args)]
    capacities = kernels.spec.values

    def plans(tile):
        return tuple(make_plan(w, capacities["vmem_usable_bytes"], capacities["hbm_usable_bytes"], tile)
                     for w in workloads)

    seen = {plans(base)}
    unique = []
    for tile in dict.fromkeys(candidates):
        signature = plans(tile)
        if signature not in seen:
            seen.add(signature)
            unique.append(tile)
    return unique


def node_candidates(kernels, phases):
    calls = {call for _, runs, _ in phases for call in runs if call is not None}
    if not calls:
        return None, ()
    first = next(iter(calls))
    if first.kind == "gemm":
        base = tuple(kernels.spec.execution["default_tile_mkn"])
        # Preserve native fractals/supercells. CIM only exposes M grouping.
        arch = kernels.arch
        alignment = (16, 32, 16) if arch == "ascend" else (1, 1, 1)
        if arch == "tsp":
            alignment = (1, kernels.spec.supercell_dim, kernels.spec.supercell_dim)
        limits = [max(c.args[i] for c in calls) for i in range(3)]
        if arch == "tsp":
            limits[1] = min(limits[1], kernels.spec.mxm_plane_dim)
            limits[2] = min(limits[2], kernels.spec.tile_n_capacity_per_hemisphere("INT8"))
        candidates = []
        for axis in range(1 if arch == "tsp_cim" else 3):
            unit = alignment[axis]
            limit = (limits[axis] + unit - 1) // unit * unit
            current = min(base[axis], limit)
            for size in (max(unit, current // 2 // unit * unit), min(limit, 2 * current)):
                if size != current:
                    candidates.append(base[:axis] + (size,) + base[axis + 1:])
        if arch == "tpu":
            candidates = _tpu_candidates(kernels, calls, base, candidates, limits)
        return base, candidates
    if first.kind == "route_phase":
        # Selection is a fixed distributed scalar scan in the current backend.
        return None, ()
    base = kernels.execution.policy["tile_elements"]
    # Requested vector lengths are capped by the native kernel's row/fragment.
    axis = {"embedding": 2, "rope": 2, "append": 2, "cache_component": 1, "combine": 2}.get(first.kind, 0)
    width = max(call.args[axis] for call in calls)
    if first.kind == "layout_copy":
        width = max(max(call.args[:2]) for call in calls)
    minimum = 2 if first.kind == "rope" else 1
    return base, [n for n in (max(minimum, base // 2), 2 * base)
                  if min(n, width) != min(base, width)]


def _tpu_execution_choices(spec, calls, tiles):
    config, values = spec.execution, spec.values
    gm, gn = config["cmem_groups_mn"]
    routes = [(config["cmem_mode"], gn), ("bypass", gn)]
    if all(values[k] is not None for k in ("cmem_usable_bytes", "cmem_read_bandwidth_bytes_per_second",
                                           "cmem_write_bandwidth_bytes_per_second")):
        routes.extend(("tiled", n) for n in (gn, 1, 2, 4))
    routes = list(dict.fromkeys(routes))
    workloads = [Gemm(*call.args).to_workload() for call in calls]
    for tile in tiles:
        inner = [make_plan(w, values["vmem_usable_bytes"], values["hbm_usable_bytes"], tile) for w in workloads]
        seen = set()
        for mode, n in routes:
            groups = (gm, n)
            panels = [make_cmem_plan(spec, w, plan, mode, groups, config["cmem_buffer_slots"])
                      for w, plan in zip(workloads, inner)]
            signature = tuple((p["mode"], tuple(p["outer_tile_mkn"]), p["buffer_slots"]) for p in panels)
            if signature not in seen:
                seen.add(signature)
                yield TPUGemmChoice(tile, mode, groups)


def select_node_tile(graph, node, phases):
    base, candidates = node_candidates(graph.k, phases)
    tpu_gemm = graph.k.arch == "tpu" and isinstance(base, tuple)
    if not candidates and not tpu_gemm:
        graph.execute_node(node, phases)
        return
    choices = (None, *candidates)
    if tpu_gemm:
        calls = sorted({call for _, runs, _ in phases for call in runs if call}, key=lambda call: call.args)
        choices = _tpu_execution_choices(graph.k.spec, calls, (base, *candidates))
    trials, best, selected, first_error = [], None, None, None
    for tile in choices:
        trial = node.copy()
        if tpu_gemm:
            entry = {"requested": tile.mkn, "cmem": tile.cmem_options()}
        else:
            entry = {"requested": base if tile is None else tile}
        trials.append(entry)
        try:
            graph.execute_node(trial, phases, tile)
        except BlockCapacityError as exc:
            first_error = first_error or exc
            entry["capacity_error"] = exc.to_dict()
            continue
        entry["cycles"] = trial["local_compute_cycles"]
        if tpu_gemm:
            entry["per_tensorcore_shape"] = [graph.k.resolve(call, tile).tile_details for call in calls]
        if best is None or entry["cycles"] < best["local_compute_cycles"]:
            best, selected = trial, entry
    if best is None:
        raise first_error
    node.update(best)
    node["tile_search"] = dict(parameter="tile_mkn" if isinstance(base, tuple) else "tile_elements",
                               default_requested=base, selected_requested=selected["requested"], candidates=trials)
    if tpu_gemm:
        node["tile_search"].update(default_cmem=trials[0]["cmem"], selected_cmem=selected["cmem"])
