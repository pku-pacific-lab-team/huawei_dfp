"""Capacity-constrained SM tiling and shared SMEM/RF buffer allocation."""
from dataclasses import asdict, dataclass

from ..capacity import CapacityExceeded


def align_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class TilePlan:
    m: int
    k: int
    n: int
    epilogue_chunk_bytes: int
    hbm_logical_footprint_bytes: int

    def to_dict(self):
        return asdict(self)


def _shrink(value, step):
    if value > step:
        return max(step, (value // 2 // step) * step)
    return max(1, value // 2)


def make_plan(workload, capacities, hbm_bytes, tile=(64, 128, 64), mma_mkn=(16, 32, 8)):
    if len(tile) != 3 or any(type(v) is not int or v <= 0 for v in tile):
        raise ValueError("tile must contain three positive integers (M, K, N)")
    if type(hbm_bytes) is not int or hbm_bytes <= 0:
        raise ValueError("usable HBM capacity must be a positive integer")
    M, K, N = workload.shape
    logical = M * K + K * N + 4 * M * N
    if logical > hbm_bytes:
        raise ValueError("Logical A/B/C footprint exceeds usable HBM capacity")
    if capacities["RF"] < 4:
        raise CapacityExceeded("RF cannot hold one INT32 accumulator element", "RF", 4, capacities["RF"])
    if capacities["SMEM"] < 6:
        raise CapacityExceeded("SMEM cannot hold one minimal input and epilogue element", "SMEM", 6, capacities["SMEM"])

    mma_m, mma_k, mma_n = mma_mkn
    m, k, n = min(tile[0], M), min(tile[1], K), min(tile[2], N)

    def min_epilogue(rows, cols):
        return min(4 * rows * cols, 1024 if capacities["SMEM"] >= 1026 else 4)

    while True:
        if 4 * m * n > capacities["RF"]:
            if m >= n and m > 1:
                m = _shrink(m, mma_m)
            elif n > 1:
                n = _shrink(n, mma_n)
            else:
                raise CapacityExceeded("RF cannot hold the minimal output tile", "RF", 4 * m * n, capacities["RF"])
        elif (m + n) * k + min_epilogue(m, n) > capacities["SMEM"]:
            if k > 1 and (k >= m and k >= n or (m == 1 and n == 1)):
                k = _shrink(k, mma_k)
            elif m >= n and m > 1:
                m = _shrink(m, mma_m)
            elif n > 1:
                n = _shrink(n, mma_n)
            elif k > 1:
                k = _shrink(k, mma_k)
            else:
                raise CapacityExceeded("SMEM cannot hold one minimal tile and epilogue chunk",
                                       "SMEM", (m + n) * k + min_epilogue(m, n), capacities["SMEM"])
        else:
            break

    avail = capacities["SMEM"] - (m + n) * k
    epilogue_cap = max(min_epilogue(m, n), (capacities["SMEM"] // 4) // 4 * 4)
    epilogue_limit = min(avail, epilogue_cap)
    if 4 * m * n <= epilogue_limit:
        epilogue = 4 * m * n
    elif epilogue_limit >= 1024:
        epilogue = (epilogue_limit // 1024) * 1024
    else:
        epilogue = max(4, (epilogue_limit // 4) * 4)
    return TilePlan(m, k, n, epilogue, logical)


def buffer_slots(plan, capacities, requested=2):
    """Allocate RF slots and partition shared SMEM between input and epilogue slots."""
    if type(requested) is not int or requested not in (1, 2):
        raise ValueError("buffers must be 1 or 2")
    rf_slot_bytes = 4 * plan.m * plan.n
    rf_slots = min(requested, capacities["RF"] // rf_slot_bytes)

    input_slot_bytes = (plan.m + plan.n) * plan.k
    epilogue_slot_bytes = plan.epilogue_chunk_bytes
    rem_for_inputs = capacities["SMEM"] - epilogue_slot_bytes
    input_slots = min(requested, rem_for_inputs // input_slot_bytes)
    rem_for_epilogue = capacities["SMEM"] - input_slots * input_slot_bytes
    epilogue_slots = min(requested, rem_for_epilogue // epilogue_slot_bytes)

    return {
        "SMEM": {
            "slots": input_slots,
            "input_slots": input_slots,
            "input_slot_bytes": input_slot_bytes,
            "epilogue_slots": epilogue_slots,
            "epilogue_slot_bytes": epilogue_slot_bytes,
            "allocated_bytes": input_slots * input_slot_bytes + epilogue_slots * epilogue_slot_bytes,
        },
        "RF": {
            "slots": rf_slots,
            "slot_bytes": rf_slot_bytes,
            "allocated_bytes": rf_slots * rf_slot_bytes,
        },
    }
