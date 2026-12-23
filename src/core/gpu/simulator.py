"""Single-SM GEMM counts and resource-constrained tile scheduling for NVIDIA GPUs."""
from fractions import Fraction
import math

from ...hardware.gpu import ROUTES
from ..ascend.cache import PanelCache
from ..ascend.schedule import Schedule
from ..metrics import attach_contract, attach_timing_breakdowns
from .tiling import align_up, buffer_slots, make_plan


def _timing_inputs(spec):
    spec.require_timing()
    names = spec.timing_parameter_names()
    provenance = spec.provenance()
    parameters = {name: {**provenance[name], "selection": "configured"} for name in names}
    rate = Fraction(str(parameters["tensor_core.macs_per_cycle"]["value"]))
    routes = {route: Fraction(str(value)) for route, value in spec.route_services().items()}
    return rate, routes, parameters


class GPUSimulator:
    def __init__(self, spec):
        self.spec = spec

    def simulate(self, workload, mode="count", tile=None, *, buffers=None, trace=False, shared_a_units=1):
        if workload.data_format != "INT8" or workload.accumulation_dtype != "INT32" or workload.output_dtype != "INT32":
            raise ValueError("GPU simulator supports INT8 inputs / INT32 accumulation and output only; use --format INT8")
        if mode not in {"count", "timing"}:
            raise ValueError("mode must be count or timing")
        if type(shared_a_units) is not int or shared_a_units < 1:
            raise ValueError("shared_a_units must be a positive integer")
        execution = self.spec.execution
        tile = tuple(execution["default_tile_mkn"]) if tile is None else tile
        buffers = execution["buffer_slots"] if buffers is None else buffers
        if type(buffers) is not int or buffers not in (1, 2):
            raise ValueError("buffers must be 1 or 2")
        if trace and mode != "timing":
            raise ValueError("trace requires timing mode")

        timed = mode == "timing"
        spec = self.spec
        if timed:
            rate, routes, parameters = _timing_inputs(spec)
        spec.require_count_capacities()
        mma_m, mma_k, mma_n = spec.mma_mkn
        plan = make_plan(workload, spec.capacities, spec.chip["hbm_usable_bytes"], tile, spec.mma_mkn)
        chip_l2_bytes = spec.chip["l2_bytes"]
        a_strip_bytes = min(plan.m, workload.M) * workload.K
        shared_a_l2 = shared_a_units > 1 and a_strip_bytes <= chip_l2_bytes // 2
        l2_capacity = (
            max(0, spec.l2_capacity() - math.ceil(a_strip_bytes / shared_a_units))
            if shared_a_l2 else spec.l2_capacity()
        )
        cache = PanelCache(l2_capacity)
        seen_shared_a = set()
        shared_a_hbm_bytes = 0
        allocation = buffer_slots(plan, spec.capacities, buffers)

        input_tail = None
        smem_in_released = [None] * allocation["SMEM"]["input_slots"]
        smem_ep_released = [None] * allocation["SMEM"]["epilogue_slots"]
        rf_released = [None] * allocation["RF"]["slots"]
        schedule = Schedule(execution["rules"]["route_resources"]) if timed else None
        stages = {r: {"bytes": 0, "transfers": 0, "cycles": 0 if timed else None} for r in ROUTES}
        peak = {"SMEM": 0, "RF": 0}
        macs = active_macs = compute_cycles = output_tiles = compute_blocks = chunks = 0

        def transfer(route, size, dependencies=(), *, service_size=None, **coordinates):
            stages[route]["bytes"] += size
            stages[route]["transfers"] += 1
            if timed:
                payload = size if service_size is None else service_size
                service = math.ceil(payload / routes[route]) + execution["fixed_latency_cycles"]["transfer_startup"]
                stages[route]["cycles"] += service
                return schedule.add(route, service, dependencies, bytes=size, **coordinates)
            return None

        def load_input(key, size, slot_dep, **coordinates):
            nonlocal input_tail, shared_a_hbm_bytes
            if shared_a_l2 and coordinates.get("operand") == "A":
                first_miss = key not in seen_shared_a
                state = "miss" if first_miss else "hit"
                coords = {**coordinates, "cache_status": state, "cache_key": list(key), "shared_a_l2": True}
                dependencies = [slot_dep, input_tail]
                if first_miss:
                    seen_shared_a.add(key)
                    shared_a_hbm_bytes += size
                    amortized = Fraction(size, shared_a_units)
                    fetch = transfer("hbm_to_l2", size, dependencies, service_size=amortized, **coords)
                    fill = transfer("l2_fill", size, [fetch], service_size=amortized, **coords)
                    dependencies = [fill]
                loaded = transfer("l2_to_smem", size, dependencies, **coords)
                input_tail = loaded
                return loaded
            state = cache.access(key, size)
            coords = {**coordinates, "cache_status": state, "cache_key": list(key)}
            dependencies = [slot_dep, input_tail]
            if state == "bypass":
                loaded = transfer("hbm_to_smem", size, dependencies, **coords)
            else:
                if state == "miss":
                    fetch = transfer("hbm_to_l2", size, dependencies, **coords)
                    fill = transfer("l2_fill", size, [fetch], **coords)
                    dependencies = [fill]
                loaded = transfer("l2_to_smem", size, dependencies, **coords)
            input_tail = loaded
            return loaded

        # Output-stationary MNK: INT32 C stays in RF across all K blocks,
        # then exports via SMEM epilogue chunks to HBM (bypassing L2).
        for mi in range(0, workload.M, plan.m):
            m = min(plan.m, workload.M - mi)
            m_pad = align_up(m, mma_m)
            for ni in range(0, workload.N, plan.n):
                n = min(plan.n, workload.N - ni)
                n_pad = align_up(n, mma_n)
                output_tiles += 1
                tile_id = output_tiles - 1
                c_slot = tile_id % allocation["RF"]["slots"]
                first_compute = last_compute = None
                peak["RF"] = max(peak["RF"], 4 * m * n)

                for ki in range(0, workload.K, plan.k):
                    k = min(plan.k, workload.K - ki)
                    k_pad = align_up(k, mma_k)
                    in_slot = compute_blocks % allocation["SMEM"]["input_slots"]
                    coords = {"tile": tile_id, "block": compute_blocks}
                    load_a = load_input(("A", mi, ki, m, k), m * k, smem_in_released[in_slot], operand="A", **coords)
                    load_b = load_input(("B", ki, ni, k, n), k * n, smem_in_released[in_slot], operand="B", **coords)
                    feed = transfer("smem_to_tc", (m + n) * k, [load_a, load_b], **coords)
                    peak["SMEM"] = max(peak["SMEM"], (m + n) * k)
                    macs += m_pad * k_pad * n_pad
                    active_macs += m * k_pad * n_pad
                    if timed:
                        service = math.ceil(m_pad * k_pad * n_pad / rate) + execution["fixed_latency_cycles"]["compute_startup"]
                        compute_cycles += service
                        last_compute = schedule.add(
                            "compute", service, [feed, last_compute, rf_released[c_slot]],
                            macs=m_pad * k_pad * n_pad, **coords
                        )
                        if first_compute is None:
                            first_compute = last_compute
                        schedule.hold("SMEM_IN", in_slot, (m + n) * k, load_a, feed)
                    smem_in_released[in_slot] = feed
                    compute_blocks += 1

                for offset in range(0, 4 * m * n, plan.epilogue_chunk_bytes):
                    size = min(plan.epilogue_chunk_bytes, 4 * m * n - offset)
                    peak["SMEM"] = max(peak["SMEM"], size)
                    ep_slot = chunks % allocation["SMEM"]["epilogue_slots"]
                    export = transfer("rf_to_smem", size, [last_compute, smem_ep_released[ep_slot]], tile=tile_id, chunk=chunks)
                    store = transfer("smem_to_hbm", size, [export], tile=tile_id, chunk=chunks)
                    smem_ep_released[ep_slot] = store
                    if timed:
                        schedule.hold("SMEM_EP", ep_slot, size, export, store)
                    chunks += 1
                rf_released[c_slot] = export
                if timed:
                    schedule.hold("RF", c_slot, 4 * m * n, first_compute, export)

        service_cycles = compute_cycles + sum(stage["cycles"] for stage in stages.values()) if timed else None
        scheduled = schedule.run(trace) if timed else None
        cycles = scheduled["total_cycles"] if timed else None
        time_ns = cycles / spec.clock_ghz if timed and spec.clock_ghz is not None else None
        useful = 2 * workload.M * workload.K * workload.N

        actions = {
            "hbm_read_bytes": {
                "count": stages["hbm_to_l2"]["bytes"] + stages["hbm_to_smem"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "hbm_write_bytes": {
                "count": stages["smem_to_hbm"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "l2_fill_bytes": {
                "count": stages["l2_fill"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "l2_read_bytes": {
                "count": stages["l2_to_smem"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "smem_input_write_bytes": {
                "count": stages["l2_to_smem"]["bytes"] + stages["hbm_to_smem"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "smem_input_read_bytes": {
                "count": stages["smem_to_tc"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "smem_epilogue_write_bytes": {
                "count": stages["rf_to_smem"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "smem_epilogue_read_bytes": {
                "count": stages["smem_to_hbm"]["bytes"],
                "unit": "byte", "scope": "sm", "basis": "logical_payload",
            },
            "tensorcore_mac": {
                "count": macs, "unit": "MAC", "scope": "sm", "basis": "padded_arithmetic",
            },
            "active_tensorcore_mac": {
                "count": active_macs, "unit": "MAC", "scope": "sm", "basis": "active_m_padded_kn_arithmetic",
            },
        }

        result = {
            "schema_version": 1,
            "model": spec.model,
            "mode": mode,
            "workload": workload.to_dict(),
            "boundary": {
                "scope": "single_sm",
                "simulated_sms": 1,
                "start": "logical_INT8_A_B_in_HBM",
                "end": "logical_INT32_C_in_HBM",
                "input_preparation_included": False,
                "output_padding_trim_included": False,
                "numeric_values_simulated": False,
            },
            "strategy": {
                "name": "output_stationary",
                "loop_order": "MNK",
                "selected": plan.to_dict(),
                "cross_output_tile_local_reuse": False,
                "cross_output_tile_l2_reuse": True,
                "overlap": "resource_constrained",
                "buffering": {
                    "requested_slots": buffers,
                    "effective": allocation,
                    "policy": "keep tile; partition shared SMEM across input and epilogue slots",
                },
            },
            "counts": {
                "useful_ops": useful,
                "executed_padded_ops": 2 * macs,
                "tensorcore_mac": macs,
                "active_tensorcore_mac": active_macs,
                "compute_blocks": compute_blocks,
                "int8_mma_tiles": macs // (mma_m * mma_k * mma_n),
                "output_tiles": output_tiles,
                "logical_output_bytes": 4 * workload.M * workload.N,
            },
            "stages": stages,
            "cache": {
                "model": "operand_panel_lru",
                "status": "assumed",
                **cache.summary(),
                "shared_a_units": shared_a_units,
                "shared_a_l2": shared_a_l2,
                "shared_a_hbm_bytes": shared_a_hbm_bytes,
                "accounting": "miss_bytes = HBM reads including oversize bypass; read_bytes = all cached input requests; fill_bytes = allocated misses.",
            },
            "memory": {
                "SMEM": {
                    "scope": "sm",
                    "capacity_bytes": spec.capacities["SMEM"],
                    "peak_bytes": allocation["SMEM"]["allocated_bytes"],
                    "peak_payload_bytes": peak["SMEM"],
                    "allocation_basis": "fixed input and epilogue slots reserved in shared SMEM",
                    **allocation["SMEM"],
                },
                "RF": {
                    "scope": "sm",
                    "capacity_bytes": spec.capacities["RF"],
                    "peak_bytes": allocation["RF"]["allocated_bytes"],
                    "peak_payload_bytes": peak["RF"],
                    "allocation_basis": "fixed accumulator slots reserved in SM Register File",
                    **allocation["RF"],
                },
                "l2": {
                    "scope": "sm_share_of_chip",
                    "chip_capacity_bytes": spec.chip["l2_bytes"],
                    "capacity_bytes": cache.capacity,
                    "peak_bytes": cache.peak,
                    "resident_bytes_at_end": cache.used,
                    "allocation_basis": "floor(chip L2 / architectural SMs); all capacity usable; no idle-SM borrowing",
                    "unit_of_replacement": "complete logical SMEM operand panel",
                },
                "hbm": {
                    "scope": "chip",
                    "physical_bytes": spec.chip["hbm_physical_bytes"],
                    "usable_bytes": spec.chip["hbm_usable_bytes"],
                    "logical_footprint_bytes": plan.hbm_logical_footprint_bytes,
                    "allocation_basis": "logical A/B/C coexist; no host offload or extra full PSUM",
                },
            },
            "timing": {
                "status": "analytical_estimate" if timed else "not_computed",
                "policy": "resource_pipeline",
                "compute_cycles": compute_cycles if timed else None,
                "total_cycles": cycles,
                "time_ns": time_ns,
                "throughput_gops": useful / time_ns if time_ns else None,
                "missing_parameters": spec.missing_timing(),
            },
            "action_counts": actions,
            "energy": {"status": "not_evaluated", "total_pj": None, "reason": "Kernel counters are priced by the energy model."},
            "hardware_derived": spec.derived(),
            "parameter_provenance": spec.provenance(),
            "limitations": [
                "Single-SM coarse analytical estimate normalized to the configured clock; chip peak is specification arithmetic only.",
                "Panel-level LRU and analytical FIFO scheduling; no warp scheduling, bank conflicts, DRAM channel contention, or thread-block cluster multicast.",
                "Cold, equally partitioned read-only input L2 cache; outputs bypass L2. Oversize panels bypass without allocation.",
                "HBM/L2/SMEM actions count logical payload bytes, while Tensor Core MACs include MMA geometry padding.",
                "INT8 dense arithmetic only; 2:4 structured sparsity and FP8/FP4 formats are excluded.",
            ],
        }
        if timed:
            result["timing"].update(
                model="single_sm_l2_pipeline_v1",
                chip_cycles=None,
                overlapped_service_cycles=service_cycles - cycles,
                schedule=scheduled,
                parameters=parameters,
                derived_services={
                    "hbm": {
                        "scope": "single_sm",
                        "status": "assumed",
                        "share_bytes_per_second": float(spec.hbm_service()[0]),
                        "service_bytes_per_cycle": float(spec.hbm_service()[1]),
                        "routes": ["hbm_to_l2", "hbm_to_smem", "smem_to_hbm"],
                        "policy": "even chip-bandwidth share across architectural SMs; no idle-SM borrowing",
                        "input_parameters": ["chip.hbm_bandwidth_bytes_per_second", "chip.architectural_sms", "clock_freq_ghz"],
                    },
                    "l2": {
                        "scope": "single_sm",
                        "status": "assumed",
                        "service_bytes_per_cycle": float(spec.l2_service()),
                        "capacity_bytes": cache.capacity,
                        "routes": ["l2_fill", "l2_to_smem"],
                        "policy": "equal chip shares; L2 fill/read share one service; no idle-SM borrowing",
                        "input_parameters": ["chip.l2_bytes", "chip.l2_bytes_per_cycle", "chip.architectural_sms"],
                    },
                },
                assumptions=[
                    "Configured Tensor Core, SMEM, and L2 services retain provenance. HBM rate is derived from chip HBM bandwidth, SM count, and clock.",
                    "HBM fetch/output/bypass share one per-SM service; L2 fill/read share another. Cold misses fetch, fill, then read serially; C bypasses L2.",
                    "SMEM is shared across TMA input fills, Tensor Core operand reads, and epilogue writeback.",
                    "Zero configured startup allowances omit uncalibrated fixed latency.",
                ],
            )
            attach_timing_breakdowns(
                result["timing"],
                service={"compute": compute_cycles, **{r: s["cycles"] for r, s in stages.items()}},
            )
        effective = {**execution, "default_tile_mkn": list(tile), "buffer_slots": buffers}
        return attach_contract(result, effective)
