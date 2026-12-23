"""Expand logical events into ordered rounds of (source, destination, bytes, adds)."""
from collections import defaultdict


def _ring(ranks, size):
    n = len(ranks)
    words = size // 4
    chunks = [4*(words//n + (i < words%n)) for i in range(n)]
    for step in range(2*(n-1)):
        round_ = []
        for i, src in enumerate(ranks):
            length = chunks[(i-step) % n]
            if length:
                round_.append((src, ranks[(i+1) % n], length, length//4 if step < n-1 else 0))
        yield round_


def rounds(event, mapping, group_size, fabric=None):
    size = event["logical_tensor_bytes"]
    kind = event["kind"]
    ranks = event["participants"]
    if kind == "tp_all_reduce_sum":
        if event["dtype"] != "INT32" or size % 4 or event["input_bytes_per_rank"] != size:
            raise ValueError(f"Invalid reduction operands at {event['id']}")
        if fabric is not None and fabric.family == "tpu":
            # Gather and reduce along each coordinate, then reverse the same trees.
            active, tree = list(ranks), []
            axes = sorted(range(3), key=lambda a:-fabric.shape[a])
            for index,axis in enumerate(axes):
                lines = defaultdict(list)
                for r in active:
                    point = fabric.coords(mapping[r])
                    lines[tuple(point[a] for a in axes[index+1:])].append(r)
                for line in lines.values():
                    line.sort(key=lambda r:(fabric.coords(mapping[r])[axis], mapping[r]))
                while any(len(line)>1 for line in lines.values()):
                    pairs = [(b,a) for line in lines.values() for a,b in zip(line[::2],line[1::2])]
                    tree.append(pairs)
                    yield [(a,b,size,size//4) for a,b in pairs]
                    lines = {key:line[::2] for key,line in lines.items()}
                active = [line[0] for line in lines.values()]
            for pairs in reversed(tree):
                yield [(b,a,size,0) for a,b in pairs]
            return
        groups = defaultdict(list)
        for r in ranks:
            groups[mapping[r]//group_size].append(r)
        if len(groups) == 1:
            if fabric is not None and (
                (fabric.family == "tsp" and fabric.config["layout"]["local_topology"] == "clique")
                or fabric.family == "gpu"
            ):
                # Each owner reduces its word stripe, then sends that stripe back to peers.
                n = len(ranks)
                parts = [(r,4*((size//4)//n + (i < (size//4)%n))) for i,r in enumerate(ranks)]
                yield [(s,d,b,b//4) for d,b in parts if b for s in ranks if s != d]
                yield [(s,d,b,0) for s,b in parts if b for d in ranks if d != s]
                return
            yield from _ring(ranks, size)
            return
        if fabric is not None and fabric.family == "gpu":
            ordered_groups = [groups[k] for k in sorted(groups)]
            per_node = len(ordered_groups[0])
            if per_node > 1 and all(len(g) == per_node for g in ordered_groups):
                # Rail-parallel hierarchical All-Reduce:
                # 1) Intra-node NVSwitch Reduce-Scatter across S local GPUs
                # 2) Inter-node S-rail parallel Ring All-Reduce over NDR IB
                # 3) Intra-node NVSwitch All-Gather
                words = size // 4
                stripes = [4 * (words // per_node + (r < words % per_node)) for r in range(per_node)]
                rs_round = [
                    (group[src_i], group[rail], stripes[rail], stripes[rail] // 4)
                    for group in ordered_groups
                    for rail in range(per_node) if stripes[rail]
                    for src_i in range(per_node) if src_i != rail
                ]
                if rs_round:
                    yield rs_round
                rail_rings = [
                    list(_ring([group[rail] for group in ordered_groups], stripes[rail]))
                    for rail in range(per_node) if stripes[rail]
                ]
                if rail_rings:
                    for step_rounds in zip(*rail_rings, strict=True):
                        combined = [transfer for ring_round in step_rounds for transfer in ring_round]
                        if combined:
                            yield combined
                ag_round = [
                    (group[rail], group[dst_i], stripes[rail], 0)
                    for group in ordered_groups
                    for rail in range(per_node) if stripes[rail]
                    for dst_i in range(per_node) if dst_i != rail
                ]
                if ag_round:
                    yield ag_round
                return
        tree = []
        stride = 1
        while stride < max(map(len, groups.values())):
            pairs = [(group[i+stride], group[i])
                     for group in groups.values() for i in range(0,len(group)-stride,2*stride)]
            tree.append(pairs)
            yield [(a,b,size,size//4) for a,b in pairs]
            stride *= 2
        yield from _ring([g[0] for g in groups.values()], size)
        for pairs in reversed(tree):
            yield [(b,a,size,0) for a,b in pairs]
    elif kind in ("tp_gather", "tp_all_gather"):
        shards = event["input_shards"]
        start = 0
        for shard in sorted(shards, key=lambda s:s["columns"][0]):
            lo, hi = shard["columns"]
            if lo != start or hi < lo or shard["payload_bytes"] != (hi-lo)*size//event["shape"][-1]:
                raise ValueError(f"Invalid shard interval at {event['id']}")
            start = hi
        if ({s["chip"] for s in shards} != set(ranks) or sum(s["payload_bytes"] for s in shards) != size
                or len(shards) != len(ranks) or start != event["shape"][-1] or not
                set(event["destinations"]) <= set(ranks)):
            raise ValueError(f"Invalid shards at {event['id']}")
        yield [(s["chip"], dest, s["payload_bytes"], 0) for s in shards
               for dest in event["destinations"] if s["chip"] != dest]
    elif "deliveries" in event:
        yield [(d["source"], d["destination"], size, 0) for d in event["deliveries"]
               if d["source"] != d["destination"]]
    else:
        raise ValueError(f"Unknown logical operation {kind}")
