"""Explicit analytical execution policies, separate from physical inventory."""
from copy import deepcopy


PROFILES = {
    "ascend": ("single_core", "HBM", {"resource_pipeline"}, {"serialized"},
               {"compute_startup", "transfer_startup"}),
    "tpu": ("single_tensorcore", "HBM", {"resource_pipeline", "serial"}, {"serialized"},
            {"transfer_startup"}),
    "tsp": ("single_hem", "local_MEM", {"row_pipeline"}, {"background"}, set()),
    "cim_tsp": ("single_hem", "local_MEM", {"static_wave_pipeline"}, {"serialized", "background"},
                {"local_pipeline", "context_switch"}),
    "h100": ("single_sm", "HBM", {"resource_pipeline"}, {"serialized"},
             {"compute_startup", "transfer_startup"}),
    "a100": ("single_sm", "HBM", {"resource_pipeline"}, {"serialized"},
             {"compute_startup", "transfer_startup"}),
}


def read_execution(raw, architecture):
    fields = {"scope", "resident_boundary", "schedule", "default_tile_mkn", "buffer_slots",
              "weight_load_overlap", "fixed_latency_cycles", "rules"}
    if architecture == "tpu":
        fields.update(("cmem_mode", "cmem_groups_mn", "cmem_buffer_slots"))
    if architecture in {"ascend", "h100", "a100"}:
        fields.add("l2")
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ValueError("execution: explicit execution policy fields required")
    if architecture == "tpu":
        if type(raw["cmem_buffer_slots"]) is not int or raw["cmem_buffer_slots"] not in (1, 2):
            raise ValueError("execution.cmem_buffer_slots must be 1 or 2")
        if not isinstance(raw["cmem_mode"], str) or raw["cmem_mode"] not in ("bypass", "tiled"):
            raise ValueError("execution.cmem_mode must be bypass or tiled")
        groups = raw["cmem_groups_mn"]
        if not isinstance(groups, list) or len(groups) != 2 or any(type(n) is not int or n <= 0 for n in groups):
            raise ValueError("execution.cmem_groups_mn must contain two positive integer block counts")
    scope, boundary, schedules, overlaps, latencies = PROFILES[architecture]
    if any(not isinstance(raw[key], str) for key in ("scope", "resident_boundary", "schedule", "weight_load_overlap")):
        raise ValueError("execution: scope, boundary and policies must be strings")
    if (raw["scope"] != scope or raw["resident_boundary"] != boundary or
            raw["schedule"] not in schedules or raw["weight_load_overlap"] not in overlaps):
        raise ValueError("execution: unsupported scope, boundary or scheduling policy")
    tile = raw["default_tile_mkn"]
    if not isinstance(tile, list) or len(tile) != 3 or any(type(x) is not int or x <= 0 for x in tile):
        raise ValueError("execution.default_tile_mkn must contain positive M/K/N integers")
    if architecture in {"tsp", "cim_tsp"} and tile[1:] != [320, 640]:
        raise ValueError("execution: TSP reference default K/N must be 320/640")
    if type(raw["buffer_slots"]) is not int or raw["buffer_slots"] not in (1, 2):
        raise ValueError("execution.buffer_slots must be 1 or 2")
    if architecture in {"tsp", "cim_tsp"} and raw["buffer_slots"] != 1:
        raise ValueError("execution: resident TSP model requires one A/B/C allocation")
    values = raw["fixed_latency_cycles"]
    if not isinstance(values, dict) or set(values) != latencies or any(type(x) is not int or x < 0 for x in values.values()):
        raise ValueError("execution.fixed_latency_cycles: required nonnegative integer cycle allowances")
    rules = raw["rules"]
    expected = {
        "ascend": {"default_l1_k", "route_resources"},
        "tpu": {"fill_drain", "output_blocks", "input_sharing"},
        "tsp": {"inter_tile_overlap", "mem_read_write"},
        "cim_tsp": {"mapping", "wave_barrier", "mem_read_write"},
        "h100": {"route_resources"},
        "a100": {"route_resources"},
    }[architecture]
    if not isinstance(rules, dict) or set(rules) != expected:
        raise ValueError("execution.rules: unsupported rule fields")
    if architecture == "tpu" and (
        rules["fill_drain"] not in ("rows_plus_columns_minus_two", "once_per_single_wave_output")
        or rules["output_blocks"] != "serial" or rules["input_sharing"] != "ideal_within_block"
    ):
        raise ValueError("execution.rules: unsupported analytical policy")
    fixed = {
        "tsp": {"inter_tile_overlap": "weight_prefetch_and_writeback", "mem_read_write": "independent_assumed_conflict_free"},
        "cim_tsp": {"mapping": "kn_round_robin_no_m_replication", "wave_barrier": "drain",
                    "mem_read_write": "independent_assumed_conflict_free"},
    }
    if architecture == "tsp" and rules["inter_tile_overlap"] == "weight_prefetch":
        # Schema 9 callers can still supply their own capacities and latencies.
        # Describe the effective timing policy in their emitted contract.
        rules = {**rules, "inter_tile_overlap": "weight_prefetch_and_writeback"}
        raw = {**raw, "rules": rules}
    if architecture in fixed and rules != fixed[architecture]:
        raise ValueError("execution.rules: unsupported analytical policy")
    if architecture in {"ascend", "h100", "a100"}:
        l2 = {"mode": "panel_lru", "initial_state": "cold",
              "capacity_policy": "equal_partition_all_capacity",
              "bandwidth_policy": "equal_partition_no_borrow",
              "output_policy": "bypass", "oversized_read_policy": "bypass_no_allocate",
              "miss_pipeline": "fetch_fill_read_serial", "request_order": "program_order"}
        if raw["l2"] != l2:
            raise ValueError("execution.l2: explicit supported panel-LRU policies required")
        if architecture == "ascend" and (type(rules["default_l1_k"]) is not int or rules["default_l1_k"] <= 0 or rules["default_l1_k"] % 32):
            raise ValueError("execution.rules.default_l1_k must align to K32")
        routes = rules["route_resources"]
        expected_routes = (
            {"hbm_to_l2", "l2_fill", "l2_to_l1", "hbm_to_l1", "l1_l0a", "l1_l0b", "compute", "l0c_ub", "ub_to_hbm"}
            if architecture == "ascend"
            else {"hbm_to_l2", "l2_fill", "l2_to_smem", "hbm_to_smem", "smem_to_tc", "compute", "rf_to_smem", "smem_to_hbm"}
        )
        if not isinstance(routes, dict) or set(routes) != expected_routes:
            raise ValueError("execution.rules.route_resources: expected all stages including L2")
        if any(not isinstance(v, list) or not v or
               any(not isinstance(r, str) or not r for r in v) or len(set(v)) != len(v) for v in routes.values()):
            raise ValueError("execution.rules.route_resources: invalid resource list")
    return deepcopy(raw)
