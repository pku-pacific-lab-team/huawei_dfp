"""Single-SM HBM -> SMEM -> Vector (CUDA Core) -> SMEM -> HBM, with L2 bypass."""
from collections import Counter
from fractions import Fraction

from ...hardware.gpu import VECTOR_OPERATION_COSTS
from ..vector import build_result, cycles, dma_actions, dma_counts, positive, tile_groups
from ..vector_resources import gpu_services


def simulate(op, spec, execution, *, mode, tile_elements=None):
    footprint = (len(op.inputs) + 1) * op.numel * 4
    hbm = positive(spec.chip["hbm_usable_bytes"], "chip.hbm_usable_bytes")
    if footprint > hbm:
        raise ValueError("unsupported_capacity: Vector tensors exceed HBM capacity")
    local = spec.capacities["SMEM"]
    tile, groups = tile_groups(op.numel, tile_elements, execution, local // (4 * (len(op.inputs) + 1)))
    stages, services = Counter(), {}
    required = [
        "chip.hbm_bandwidth_bytes_per_second",
        "chip.architectural_sms",
        "clock_freq_ghz",
        "transfers.smem_read_bpc",
        "transfers.smem_write_bpc",
        "vector.base_ops_per_cycle",
        "vector." + VECTOR_OPERATION_COSTS[op.operation],
    ]
    if mode == "timing":
        resources = gpu_services(spec, True)
        hbm_bpc, read, write = resources.hbm_bpc, resources.read_bpc, resources.write_bpc
        services = {"hbm_bpc": float(hbm_bpc), "smem_read_bpc": float(read), "smem_write_bpc": float(write)}
        for n, repeats in groups:
            stages["hbm_to_smem"] += repeats * len(op.inputs) * cycles(4 * n, min(hbm_bpc, write), execution.policy["transfer_startup_cycles"])
            stages["smem_operand_read"] += repeats * cycles(4 * n * len(op.inputs), read)
            stages["vector_compute"] += repeats * (spec.vector_service_cycles({op.operation: n}) + execution.policy["compute_startup_cycles"])
            stages["smem_result_write"] += repeats * cycles(4 * n, write)
            stages["smem_to_hbm"] += repeats * cycles(4 * n, min(hbm_bpc, read), execution.policy["transfer_startup_cycles"])
    memory = {
        "hbm": {"scope": "chip", "usable_bytes": int(hbm), "logical_footprint_bytes": footprint},
        "smem": {"scope": "sm", "usable_bytes": local, "allocated_bytes": tile * 4 * (len(op.inputs) + 1), "slots": 1},
        "layout": "Disjoint inputs/output; one SMEM tile working set; logical payload, no L2 allocation",
    }
    return build_result(
        op, spec, execution, mode, memory, groups, dma_counts(op, "smem"), stages, dma_actions("smem"),
        None if spec.clock_ghz is None else float(Fraction(str(spec.clock_ghz)) * 10**9),
        boundary={"start": "tensors_in_HBM", "end": "output_in_HBM", "l2_policy": "bypass"},
        services=services, required_parameters=required,
    )
