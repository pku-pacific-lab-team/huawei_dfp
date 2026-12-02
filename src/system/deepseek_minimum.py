"""Resident capacity lower bounds for DeepSeek placements on the two TSPs."""
from functools import cache
from math import ceil

from ..models.block_graph import BlockCapacityError, widths
from ..models.deepseek_model import R1Profiles, inventory
from ..models.deepseek_experts import R1Kernels
from ..models.deepseek_placement import attention_shape, compact_tsp_stages, simulated_layers, span


def _packing_ceiling(p, free, head_counts, chip_count, moe_layers):
    """Upper-bound the experts in disjoint groups of arbitrary widths and rank order."""
    cap = p.k.capacity
    degrees = sorted(set(head_counts), reverse=True)
    # Within each head-count class let every rank use the best available room.
    # Balanced heads give at most two classes. Relax the second to dominate both.
    budgets = [tuple(map(max, zip(*(r for r, h in zip(free, head_counts) if h == degree))))
               for degree in degrees]
    weak = budgets[0]
    strong = tuple(map(max, zip(*budgets)))
    nw = head_counts.count(degrees[0])
    ns = len(free) - nw
    nd = chip_count - len(free)
    options = []
    for size in range(1, chip_count + 1):
        limits = [[], [], []]
        for i, cols in enumerate(widths(p.config["moe_intermediate_size"], size)):
            weight = p.alloc(("expert", 1, cols, size, i == 0), "weight")
            for row, room in zip(limits, (weak, strong, (cap,) * p.k.units)):
                row.append(min(b // (w * moe_layers) for b, w in zip(room, weight) if w))
        weak_limits, strong_limits = [sorted(row, reverse=True) for row in limits[:2]]
        dedicated_limit = min(limits[2])
        for w in range(min(nw, size) + 1):
            for s in range(min(ns, size-w) + 1):
                d = size-w-s
                # At least w slots fit weak ranks, and w+s slots fit the more
                # generous class. Ignoring their precise assignment is optimistic.
                n = min(dedicated_limit, weak_limits[w-1] if w else dedicated_limit,
                        strong_limits[w+s-1] if w+s else dedicated_limit)
                if n and d <= nd:
                    options.append((w, s, d, n))

    @cache
    def best(w, s, d):
        return max((n + best(w-a, s-b, d-c) for a,b,c,n in options
                    if a <= w and b <= s and c <= d), default=0)

    return best(nw, ns, nd)


def resident_lower_bound(c, request, arch, hardware, *, backbone=False):
    """Use actual native inventories and a relaxed expert packing problem."""
    p = R1Profiles(R1Kernels(arch, hardware, "count", c), c, request)
    unit = p.k.capacity
    chip_bytes = unit * p.k.units
    length = request.sequence_length + request.decode_steps
    kv = request.batch * length * (c["kv_lora_rank"] + c["qk_rope_head_dim"])
    rope = length * 4 * c["qk_rope_head_dim"]
    max_layers = (chip_bytes-rope) // kv
    if max_layers != 2:
        return None
    layers = simulated_layers(c, backbone)
    witness = [len(s["chips"]) for s in compact_tsp_stages(c, backbone=backbone)]
    required = c["n_routed_experts"] + c["n_shared_experts"]
    expert_bytes = 3 * c["hidden_size"] * c["moe_intermediate_size"]
    packing = []

    @cache
    def transient(shape):
        graph = p.shapes(*shape)
        peak = graph.capacity()["unit_peak_bytes"]
        fixed = [p.alloc(shape, role) for role in ("weight", "kv_cache", "rope_table")]
        return [v - sum(owned) for v, owned in zip(peak, zip(*fixed))]

    def attention_free(start, end, tp, dense, moe):
        ranks = list(range(tp))
        stage = dict(layers=[start,end], chips=ranks, attention_chips=ranks, expert_groups=[],
                     expert_owners=[], shared_group=None)
        # Empty groups omit all expert weights. Keep native endpoint weights, KV,
        # router buffers and mandatory temporary allocations of the attention ranks.
        chips = inventory(c, request, [stage], p, backbone=backbone)
        free = []
        for rank, chip in chips.items():
            shapes = []
            if dense:
                shapes.append(attention_shape(chip, stage, length, True))
            if moe:
                shapes.append(attention_shape(chip, stage, length, False))
                if rank == 0:
                    shapes.append(("router", request.batch))
            if not backbone and start == layers.start:
                shapes.append(("embedding", span(chip, "embedding_columns")))
            if not backbone and end == layers.stop:
                shapes.append(("head", span(chip, "vocab_columns"), rank == 0, False))
            extra = map(max, zip(*(transient(s) for s in shapes)))
            free.append(tuple(unit-v-t for v,t in zip(chip["unit_peak_bytes"], extra)))
        return free

    stage_bounds = {}
    best = [0]
    for end in range(layers.start + 1, layers.stop + 1):
        alternatives = []
        for start in range(max(layers.start, end-max_layers), end):
            dense = max(0, min(end, c["first_k_dense_replace"])-start)
            moe = end-start-dense
            key = (dense, moe, not backbone and start == layers.start, not backbone and end == layers.stop)
            if key not in stage_bounds:
                # Capping a lower bound at the single-layer witness cost is
                # sufficient: a more expensive merged stage cannot improve it.
                bound = sum(witness[start-layers.start:end-layers.start])
                # Entry t-1 is the necessary chip count at attention TP t.
                # None means that TP cannot fit the attention ranks alone.
                tp_bounds = []
                for tp in range(1, min(c["num_attention_heads"], bound-1) + 1):
                    if tp >= bound:
                        break
                    try:
                        free = attention_free(start, end, tp, dense, moe)
                    except BlockCapacityError:
                        tp_bounds.append(None)
                        continue
                    finally:
                        p.shapes.cache_clear()
                    if min(map(min, free)) < 0:
                        tp_bounds.append(None)
                        continue
                    resident = tp*chip_bytes - sum(map(sum, free))
                    lower = max(tp, ceil((resident + moe*required*expert_bytes) / chip_bytes))
                    while moe and lower < bound:
                        heads = widths(c["num_attention_heads"], tp)
                        ceiling = _packing_ceiling(p, free, heads, lower, moe)
                        if ceiling >= required:
                            break
                        packing.append(dict(layers=[start,end], attention_tp=tp, chips=lower,
                                            max_experts=ceiling, required_experts=required))
                        lower += 1
                    tp_bounds.append(lower)
                    bound = min(bound, lower)
                stage_bounds[key] = dict(dense=dense, moe=moe, embedding=key[2], head=key[3],
                                         chips=bound, attention_tp_chip_lower_bounds=tp_bounds)
            alternatives.append(best[start-layers.start] + stage_bounds[key]["chips"])
        best.append(min(alternatives))
    return dict(lower=best[-1], layer_interval=[layers.start, layers.stop], prefix_lower_bounds=best,
                max_layers_per_stage=max_layers, kv_bytes_per_layer_rank=kv,
                rope_bytes_per_attention_rank=rope, packing_exclusions=packing,
                stage_lower_bounds=list(stage_bounds.values()))
