"""LLaMA GQA on the two private MEM hemispheres of native TSP and TSP-CIM."""
from itertools import accumulate, zip_longest

from .block_graph import widths
from .grouped_attention import phases, row_softmax, row_waves


def hemisphere_jobs(groups):
    """Group rank-local query heads by their KV owner on each hemisphere."""
    starts = list(accumulate((0, *groups)))
    lanes = [[], []]
    for kv, heads in enumerate(groups):
        striped = kv == len(groups)-1 and kv % 2 == 0
        for lane in ((0, 1) if striped else (kv % 2,)):
            lanes[lane].append((kv, starts[kv], heads, striped))
    return lanes


def resident_attention(graph, query, key, value):
    k, groups = graph.k, graph.groups
    dim, length, cap = graph.d, graph.length, graph.capacity_length
    rows = graph.q
    jobs = hemisphere_jobs(groups)
    channel_parts = widths(dim, 2)
    rotary_parts = [2*w for w in widths(dim//2, 2)]
    score_shape, context_shape = (1, graph.q, length), (1, graph.q*dim)

    def exchange(label, sources, dest, routes, reads, writes, dtype, *, padded_side=None, updates=(), **details):
        # routes[src][dst] contains useful bytes. Endpoints also service local
        # copies and native padding. Each direction reserves its own MEM/stream.
        program = []
        for direction, sizes in (("read", reads), ("write", writes)):
            calls = [k.kernel("mem_transfer", size, direction, dtype, direction == padded_side)
                     if size else None for size in sizes]
            program.append((direction, calls, 1))
        graph.emit(label, sources, dest, program, updates=updates, read_bytes=sum(reads), write_bytes=sum(writes),
                   routed_bytes=routes, peer_payload_bytes=routes[0][1]+routes[1][0], **details)

    def totals(routes):
        return list(map(sum, routes)), list(map(sum, zip(*routes)))

    def flat_parts(start, stop, total):
        # Intersection of a half-open interval with each contiguous flattened shard.
        cut = (total + 1)//2
        left = max(0, min(stop, cut) - start)
        return left, stop-start-left

    caches = []
    append_routes = [[0, 0], [0, 0]]
    for label in ("key", "value"):
        sizes = [0, 0]
        for lane, queue in enumerate(jobs):
            for kv, _, _, striped in queue:
                if label == "key":
                    slots = widths(cap, 2)[lane] if striped else cap
                    if slots:
                        sizes[lane] += k.gemm_bytes(1, dim, slots)[1]
                    if not striped or (length-1) % 2 == lane:
                        for src, size in enumerate(rotary_parts):
                            append_routes[src][lane] += size
                else:
                    channels = channel_parts[lane] if striped else dim
                    sizes[lane] += k.gemm_bytes(1, cap, channels)[1]
                    start = kv*dim + (channel_parts[0] if striped and lane else 0)
                    for src, size in enumerate(flat_parts(start, start+channels, graph.kv*dim)):
                        append_routes[src][lane] += size
        name = graph.tensor(label+".cache", (1, graph.kv, cap, dim), "INT8", sizes, "kv_cache")
        graph.tensors[name].update(owners_per_local_kv_head=[
            [0,1] if kv == graph.kv-1 and kv%2 == 0 else [kv%2] for kv in range(graph.kv)],
            unpaired_group_axis="token_mod_2" if label == "key" else "contiguous_channel")
        caches.append(name)
    reads, writes = totals(append_routes)
    exchange("kv.append", [key, value, *caches], [], append_routes, reads, writes, "INT8", updates=caches,
             token_interval=[length-1, length], appended_bytes=sum(writes))

    # Keep complete softmax rows near their KV owner. Shared rows and an odd
    # middle row fill the remaining lanes using the common row-wave scheduler.
    affinity = {}
    for lane, queue in enumerate(jobs):
        for _, first, heads, striped in queue:
            for h in range(first, first+heads):
                affinity[h] = 1 if striped else 2*lane
    order = sorted(affinity, key=lambda row: (affinity[row], row))
    soft_cut = [0]*rows  # tokens [0, cut) assigned to lane 0, the rest to lane 1
    for i, row in enumerate(order):
        if i < rows//2:
            soft_cut[row] = length
        elif rows%2 and i == rows//2:
            soft_cut[row] = (length+1)//2
    elements = [sum(soft_cut), rows*length-sum(soft_cut)]

    def matrix(name, operand, cache, *, qk):
        inner = dim if qk else length
        shape = score_shape if qk else context_shape
        pack, unpack = ("query.pack", "scores.unpack") if qk else ("probabilities.pack", "context.unpack")
        pack_routes = [[0, 0], [0, 0]]
        unpack_routes = [[0, 0], [0, 0]]
        a_sizes, c_sizes, calls = [0, 0], [0, 0], [[], []]
        payload = 0
        for lane, queue in enumerate(jobs):
            for _, first, heads, striped in queue:
                n = length if qk else dim
                if striped:
                    n = widths(n, 2)[lane]
                if not n:
                    continue
                a, _, c = k.gemm_bytes(heads, inner, n)
                a_sizes[lane] += a
                c_sizes[lane] += c
                calls[lane].append(k.kernel("gemm", heads, inner, n))
                payload += inner*n
                for row in range(first, first+heads):
                    cut = soft_cut[row]
                    if qk:
                        src_bytes = rotary_parts
                        left = widths(cut, 2)[lane] if striped else cut
                        dst_counts = (left, n-left)
                    else:
                        src_bytes = (cut, length-cut)
                        start = row*dim + (channel_parts[0] if striped and lane else 0)
                        dst_counts = flat_parts(start, start+n, rows*dim)
                    for peer in range(2):
                        pack_routes[peer][lane] += src_bytes[peer]
                        unpack_routes[lane][peer] += 4*dst_counts[peer]

        a = graph.tensor(pack, (1, graph.q, inner), "INT8", a_sizes)
        exchange(pack, [operand], [a], pack_routes, totals(pack_routes)[0], a_sizes, "INT8", padded_side="write")
        raw = graph.tensor(name, shape, "INT32", c_sizes)
        program = phases("local_group_gemm", zip_longest(*calls))
        graph.emit(name, [a, cache], [raw], program, group_widths=groups, valid_kv_length=length,
                   local_gemm_calls_per_unit=list(map(len, calls)),
                   cache_read_payload_bytes=payload, distinct_cache_payload_bytes=graph.kv*length*dim)
        writes = totals(unpack_routes)[1]
        out = graph.tensor(unpack, shape, "INT32", writes)
        exchange(unpack, [raw], [out], unpack_routes, c_sizes, writes, "INT32", padded_side="read")
        return out

    scores = matrix("qk.grouped", query, caches[0], qk=True)
    graph.tensors[scores]["token_prefix_on_hemisphere_0_per_row"] = soft_cut
    prob = row_softmax(graph, scores, list(row_waves(rows, length, 2)), elements)
    ctx = matrix("pv", prob, caches[1], qk=False)
    return graph.cast("context", ctx, "INT8")
