"""Chip-local LLaMA GQA on shared HBM (Ascend AI Cores and TPU TensorCores)."""
from dataclasses import dataclass, replace
from itertools import groupby
from math import sqrt

from ..runtime.blocks import gemm_storage_shape
from .block_graph import widths
from .decoder_kernels import KernelCall


@dataclass(frozen=True)
class HeadTile:
    kv: int
    head: int  # rank-local start of query rows
    m: int
    col: int
    n: int


def head_waves(groups, n, units, alignment):
    """Schedule independent KV groups first. Fill spare lanes with disjoint output rectangles."""
    jobs = []
    first = 0
    for kv, heads in enumerate(groups):
        jobs.append(HeadTile(kv, first, heads, 0, n))
        first += heads
    for start in range(0, len(jobs), units):
        wave = jobs[start:start + units]
        while len(wave) < units:
            # Cut native N tiles first to avoid rereading KV. Splitting query rows
            # is legal even inside a padded M tile, at the cost of another KV read.
            choices = [i for i, t in enumerate(wave) if t.n > alignment or t.m > 1]
            if not choices:
                break
            i = max(choices, key=lambda i: (wave[i].n > alignment, wave[i].m * wave[i].n))
            t = wave[i]
            if t.n > alignment:
                cut = ((t.n + alignment - 1) // alignment // 2) * alignment
                wave[i] = replace(t, n=cut)
                wave.append(replace(t, col=t.col + cut, n=t.n - cut))
            else:
                cut = t.m // 2
                wave[i] = replace(t, m=cut)
                wave.append(replace(t, head=t.head + cut, m=t.m - cut))
        yield wave


def phases(label, waves):
    # Reuse repeated identical wave shapes without losing the work of any lane.
    return [(label, calls, sum(1 for _ in copies)) for calls, copies in groupby(waves)]


def lane_totals(waves, units):
    counts = [0] * units
    for wave in waves:
        for unit, value in enumerate(wave):
            counts[unit] += value
    return counts


def row_waves(rows, length, units):
    """For each wave return token widths per independent softmax row."""
    full, tail = divmod(rows, units)
    if full:
        yield [[length]] * units, full
    if tail:
        yield [widths(length, min(length, lanes)) for lanes in widths(units, tail)], 1


def row_softmax(graph, scores, plan, elements):
    shape = graph.tensors[scores]["shape"]

    def vector(name, source, dtype, kind, *args):
        out = graph.tensor(name, shape, dtype, [n * (1 if dtype == "INT8" else 4) for n in elements])
        runs = [graph.k.kernel(kind, n, *args) if n else None for n in elements]
        graph.emit(name, [source], [out], [(kind, runs, 1)])
        return out

    scaled = vector("scores.scale", scores, "FP32", "scale", 1 / sqrt(graph.d))
    out = graph.tensor("softmax", shape, "FP32", [4*n for n in elements])
    stages = []
    # Each independent row wave finishes all its passes before its lanes are
    # reused. Phase totals compress identical waves; row state is private to one row.
    for parts, repeats in plan:
        owners, sizes = [], []
        for row in parts:
            owners.append(list(range(len(sizes), len(sizes) + len(row))))
            sizes.extend(row)

        def emit(phase, lanes):
            runs = [None] * len(sizes)
            for lane in lanes:
                runs[lane] = KernelCall("softmax", (sizes[lane], graph.epsilon), phase)
            stages.append((phase, runs, repeats))

        for phase in ("row_max", "merge_fp32_max", "exponentials_and_sum", "merge_fp32_add",
                      "reciprocal", "normalize"):
            if phase.startswith("merge_"):
                trees = owners
                while any(len(row) > 1 for row in trees):
                    emit(phase, [i for row in trees for i in row[:-1:2]])
                    trees = [row[::2] for row in trees]
            elif phase == "reciprocal":
                emit(phase, [row[0] for row in owners])
            else:
                emit(phase, range(len(sizes)))
    graph.emit(out, [scaled], [out], stages, row_width=graph.length, row_count=graph.b*graph.q,
               schedule="parallel_independent_rows_then_token_shards", row_waves=plan)
    return vector("probabilities", out, "INT8", "cast", "FP32", "INT8")


def grouped_attention(graph, query, key, value):
    dim, length = graph.d, graph.length
    groups, units, kernels = graph.groups, graph.u, graph.k
    alignment = 16 if kernels.arch == "ascend" else 1
    cap = graph.capacity_length
    # Stable per-head accounting of shared HBM. Any chip-local
    # lane can read its assigned view. More readers never imply more residency.
    cache_counts = widths(graph.kv, units)
    caches = []
    for label, axes, shape in (("key", ["channel", "token"], (1, dim, cap)),
                               ("value", ["token", "channel"], (1, cap, dim))):
        _, rows, columns = gemm_storage_shape(*shape, kernels.arch, kernels.spec)
        cache = graph.tensor(label + ".cache", (1, graph.kv, cap, dim), "INT8",
                             [c * rows * columns for c in cache_counts], "kv_cache")
        graph.tensors[cache].update(storage_axes=axes, padded_shape_per_head=[rows, columns],
                                    unit_per_local_kv_head=[kv % units for kv in range(graph.kv)])
        caches.append(cache)

    # Append each channel exactly once to shared HBM, even when separate query
    # tiles will read it. Splitting a single-row output enumerates channel slices.
    append = head_waves([1]*graph.kv, dim, units, 1)
    appends = ([kernels.kernel("append", 1, 1, t.n, length, cap) for t in wave] for wave in append)
    graph.emit("kv.append", [key, value, *caches], [], phases("append", appends),
               updates=caches, token_interval=[length - 1, length], appended_bytes=2 * graph.kv * dim)

    def matrix(name, operand, cache, shape, k, n, pack, unpack, flat_sizes):
        waves = list(head_waves(groups, n, units, alignment))
        storage = [[kernels.gemm_bytes(t.m, k, t.n) for t in wave] for wave in waves]
        def sizes(axis):
            return lane_totals(([s[axis] for s in wave] for wave in storage), units)

        def layout(label, source, output_shape, allocation, *, reverse):
            dtype = graph.tensors[source]["dtype"]
            out = graph.tensor(label, output_shape, dtype, allocation)
            calls, reads, writes = [], 0, 0
            for wave, buffers in zip(waves, storage, strict=True):
                local = []
                for t, (a, _, c) in zip(wave, buffers, strict=True):
                    r, w = (c, 4 * t.m * t.n) if reverse else (t.m * k, a)
                    local.append(kernels.kernel("layout_copy", r, w, dtype, reverse))
                    reads += r
                    writes += w
                calls.append(local)
            graph.emit(label, [source], [out], phases("hbm_layout_copy", calls),
                       read_bytes=reads, write_bytes=writes)
            return out

        packed = layout(pack, operand, (1, graph.q, k), sizes(0), reverse=False)
        out = graph.tensor(name, shape, "INT32", sizes(2))
        calls = ([kernels.kernel("gemm", t.m, k, t.n) for t in wave] for wave in waves)
        graph.emit(name, [packed, cache], [out], phases("group_gemm", calls), group_widths=groups,
                   independent_kv_groups=graph.kv, output_tiles=sum(map(len, waves)),
                   valid_kv_length=length, distinct_cache_payload_bytes=graph.kv*k*n,
                   cache_read_payload_bytes=sum(k*t.n for wave in waves for t in wave))
        return layout(unpack, out, shape, flat_sizes, reverse=True)

    rows = graph.q
    plan = list(row_waves(rows, length, units))
    elements = lane_totals(([size * repeat for row in parts for size in row] for parts, repeat in plan), units)
    scores = matrix("qk.grouped", query, caches[0], (1, graph.q, length), dim, length,
                    "query.pack", "scores.unpack", [4*n for n in elements])
    prob = row_softmax(graph, scores, plan, elements)
    context = matrix("pv", prob, caches[1], (1, graph.q*dim), length, dim,
                     "probabilities.pack", "context.unpack", [4*n for n in widths(rows*dim, units)])
    return graph.cast("context", context, "INT8")
