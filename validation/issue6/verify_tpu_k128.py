"""Check the batch-1 FFN operand-feed hypothesis independently of the chip scheduler."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import verify_decode_bandwidth as bw
from generate_tpu_ffn import native as run_production
from src.core.tpu.pipeline import pipeline_cycles
from src.core.tpu.tiling import make_plan
from src.models.chip import load_hardware
from src.operators.primitives import Gemm
from src.system.report import snapshot


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(spec, k, n, tile_k, fragment, operand_bpc, *, overlap=True, fill_first=False):
    """Trace one 512-column output tile. All such tiles are identical and serial."""
    v = spec.values
    width = 512
    require(k % tile_k == tile_k % fragment == n % width == 0, 'incomplete output tile or fragment')
    require(v["mxus_per_tensorcore"] * v["mxu_columns"] == width, 'unexpected MXU geometry')
    require(v["int8_macs_per_cell_cycle"] == 1, 'unexpected MAC rate')
    require(spec.execution["rules"]["fill_drain"] == "once_per_single_wave_output", 'unsupported fill/drain rule')
    require(spec.execution["fixed_latency_cycles"]["transfer_startup"] == 0, 'nonzero transfer startup')
    clock = Fraction(str(v["clock_hz"]))
    vmem_rate = Fraction(str(v["vmem_bandwidth_bytes_per_second"])) / clock
    dma_rate = min(vmem_rate, Fraction(str(v["hbm_bandwidth_bytes_per_second"]))
                   / v["tensorcores_per_chip"] / clock)
    require(0 < operand_bpc <= vmem_rate, 'invalid operand rate')
    # Two A/B slots, one resident INT32 output. No dedicated MXU storage is assumed by the baseline.
    require(2 * (1 + width) * tile_k + 4 * width <= v["vmem_usable_bytes"], 'double buffering exceeds VMEM')
    vfree = xfree = 0
    transfers, executions, inner_gaps, boundary_gaps = [], [], [], []
    payloads = Counter()

    def move(kind, size, rate, ready=0):
        nonlocal vfree
        start = max(vfree, ready)
        vfree = start + ceil(size / rate)
        transfers.append((start, vfree, kind))
        payloads[kind] += size
        return start

    block_bytes = (1 + width) * tile_k
    fragment_bytes = (1 + width) * fragment
    move("input", block_bytes, dma_rate)
    for block in range(k // tile_k):
        for part in range(tile_k // fragment):
            # The input for the first part is fenced by the previous block's psum write.
            # For later parts only one fragment may be read ahead of MXU completion.
            ready = executions[-1][0] if part and overlap else xfree
            feed_start = move("operand", fragment_bytes, operand_bpc, ready)
            if block and part == 0:
                move("psum_read", 4 * width, vmem_rate)
            start = max(vfree, xfree)
            if part:
                require(feed_start >= executions[-1][0], 'fragment prefetched before staging slot release')
                inner_gaps.append(start - xfree)
            elif block:
                boundary_gaps.append(start - xfree)
            fill_part = 0 if fill_first else tile_k // fragment - 1
            fill = v["mxu_rows"] + v["mxu_columns"] - 2 if block == 0 and part == fill_part else 0
            xfree = start + fragment + fill
            executions.append((start, xfree))
        if (block + 1) * tile_k < k:
            move("input", block_bytes, dma_rate)
        move("psum_write", 4 * width, vmem_rate, xfree)
    move("output", 4 * width, dma_rate)

    # Half-open intervals. A shared VMEM port services only one move at a time.
    require(all(a[1] <= b[0] for a, b in zip(transfers, transfers[1:])), 'overlapping VMEM transfers')
    require(all(a[1] <= b[0] for a, b in zip(executions, executions[1:])), 'overlapping MXU executions')
    simultaneous = sum(max(0, min(end, b) - max(start, a))
                       for start, end in executions for a, b, _ in transfers)
    xbusy = sum(end - start for start, end in executions)
    vbusy = sum(end - start for start, end, _ in transfers)
    require(xbusy + vbusy - simultaneous == vfree, 'unexplained idle time')
    repeats = n // width
    return dict(elapsed=vfree * repeats, matrix=xbusy * repeats, transfer=vbusy * repeats,
                both=simultaneous * repeats, payload_bytes={k: b*repeats for k, b in payloads.items()},
                within_tile_wait_histogram={g: c*repeats for g, c in Counter(inner_gaps).items()},
                between_tile_wait_histogram={g: c*repeats for g, c in Counter(boundary_gaps).items()},
                first_two_mxu_intervals=executions[:2],
                first_two_operand_intervals=[[a,b] for a,b,kind in transfers if kind == "operand"][:2])


def audit(full_report=None):
    spec = load_hardware("tpu")
    v = spec.values
    bpc = Fraction(str(v["vmem_bandwidth_bytes_per_second"])) / Fraction(str(v["clock_hz"]))
    require(bpc == 1024, 'unexpected reference VMEM bandwidth')
    results = {}
    for name, (k, n, tile_k) in {"gate_up": (8192, 14336, 256), "down": (28672, 4096, 512)}.items():
        workload = Gemm(1, k, n).to_workload()
        plan = make_plan(workload, v["vmem_usable_bytes"], v["hbm_usable_bytes"], (256, tile_k, 512))
        native, busy = pipeline_cycles(spec, workload, plan, 2)
        controls = {}
        for rate in (1024, 513, 512, 256):
            whole = replay(spec, k, n, tile_k, tile_k, rate)
            split = replay(spec, k, n, tile_k, 128, rate)
            serial = replay(spec, k, n, tile_k, 128, rate, overlap=False)
            early_fill = replay(spec, k, n, tile_k, 128, rate, fill_first=True)
            for row in (split, serial, early_fill):
                require(row["payload_bytes"] == whole["payload_bytes"] and row["matrix"] == whole["matrix"], 'fragmentation changed traffic or matrix work')
            require(set(split["within_tile_wait_histogram"]) == {max(0, ceil(Fraction(65664, rate)) - 128)}, 'unexpected within-block wait')
            if rate == bpc:
                require((whole["elapsed"], whole["matrix"], whole["transfer"]) == (native, busy["mxu"], busy["vmem"]), 'whole-tile trace differs from native TPU')
            controls[rate] = dict(whole=whole, split=split, serialized=serial, fill_first=early_fill)
        results[name] = controls
    fingerprint = snapshot(ROOT)["source_sha256"]
    result = dict(source=fingerprint, batch=1, scope="single TensorCore FFN GEMM", nodes=results)
    if full_report is not None:
        full = json.loads(full_report.read_bytes())
        require(full["source"]["source_sha256"] == fingerprint, 'full report source mismatch')
        require(full["request"] == dict(batch=1, sequence_length=4096, decode_steps=2), 'unexpected full-model request')
        expected_variants = {"frozen", "K128_fill_first", "K128_fill_last", "K128_gate_up", "K128_gate_up_fill_first"}
        actual = run_production(spec)
        baseline = bw.replay(actual, 'tpu')
        require(full['stages'] == actual['stages'] and full['baseline'] == baseline, 'native baseline differs')
        require(full['choices_sha256'] == bw.digest(actual['tile_search']['profile_trials']), 'tile choices differ')
        require(set(full['variants']) == expected_variants, 'missing or unknown FFN variants')
        timing = {}
        for variant, case in full['variants'].items():
            nodes = ('ffn.gate', 'ffn.up', 'ffn.down.partial')
            require(set(case['nodes']) == set(nodes), f'{variant}: incomplete FFN nodes')
            gate = variant != 'frozen'
            down = gate and 'gate_up' not in variant
            early = 'fill_first' in variant
            delta = 0
            for node in nodes:
                group, shape, tile_k = ('down', [1,28672,4096], 512) if node == nodes[2] else (
                    'gate_up', [1,8192,14336], 256)
                split = down if group == 'down' else gate
                control = ('fill_first' if early else 'split') if split else 'whole'
                row = results[group][1024][control]
                trace = case['nodes'][node]
                require(trace['shape'] == shape and trace['tile'] == [256,tile_k,512], f'{variant}/{node}: shape or tile')
                for independent, archived in (('matrix','matrix'), ('elapsed','elapsed'), ('both','overlap'),
                                              ('transfer','transfer')):
                    require(row[independent] == trace['cycles'][archived], f'{variant}/{node}: {independent}')
                require(row['payload_bytes'] == trace['traffic'], f'{variant}/{node}: traffic')
                delta += row['elapsed'] - results[group][1024]['whole']['elapsed']
            expected_steps = [step + 80*delta*1000/v['clock_hz'] for step in baseline['steps_ms']]
            require(len(case['steps_ms']) == 2 and all(abs(x-y) < 1e-8 for x,y in
                    zip(case['steps_ms'], expected_steps)), f'{variant}: step latency')
            require(case['mean_ms'] == sum(case['steps_ms'])/2, f'{variant}: mean latency')
            require(all(case[k] == baseline[k] for k in ('mapping_hash','event_hash','stages_hash','traffic',
                        'active_chips','peak_capacity_fraction')), f'{variant}: network or capacity')
            timing[variant] = case['mean_ms']
        result["full_replay_ms_per_step"] = timing
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-report", type=Path, help="Also check a same-source full-model ffn-feed.json")
    parser.add_argument("--output", type=Path, help="Save the per-boundary histograms as JSON")
    args = parser.parse_args()
    data = json.dumps(audit(args.full_report), indent=2)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
