"""Replay single-sequence LLaMA with frozen production tiles and two TPU timing hypotheses."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from unittest.mock import patch

import verify_decode_bandwidth as bw
from src.hardware.tpu import TPUSpec
from src.models.decoder_kernels import TPUGemmChoice
from src.models.llama_model import ModelProfiles
from src.system.topology import digest

FFN = ('ffn.gate', 'ffn.up', 'ffn.down.partial')
VARIANTS = {'frozen': (False, False, False), 'K128_fill_last': (True, True, False),
            'K128_fill_first': (True, True, True), 'K128_gate_up': (True, False, False),
            'K128_gate_up_fill_first': (True, False, True)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native(spec, *, search=True):
    return bw.run_llama_model(bw.DecodeRequest(1, 4096, 2), 'tpu', spec,
                              stages=bw.compact_full_stages('llama3_70b', 'tpu'), auto_tile=search)


def fragment_cost(spec, dims, tile, fragment, fill_first):
    """Independent two-buffer recurrence for uniform bypass tiles with INT32 spills."""
    m, k, n = dims
    _, block, width = tile
    v = spec.values
    require(m == 1 and width == 512 and n % width == k % block == block % fragment == 0,
            'FFN replay needs complete single-wave tiles')
    require(2 * (m+width)*block + 4*width <= v['vmem_usable_bytes'], 'input buffers exceed VMEM')
    clock = Fraction(str(v['clock_hz']))
    vmem = Fraction(str(v['vmem_bandwidth_bytes_per_second'])) / clock
    dma = min(vmem, Fraction(str(v['hbm_bandwidth_bytes_per_second'])) / clock / v['tensorcores_per_chip'])
    blocks, outputs, parts = k//block, n//width, block//fragment
    operand = ceil((m+width)*fragment/vmem)
    psum = ceil(4*width/vmem)
    fetch, export = ceil((m+width)*block/dma), ceil(4*width/dma)
    fill = v['mxu_rows'] + v['mxu_columns'] - 2
    port, mxu = fetch, 0
    for b in range(blocks):
        previous_issue = 0
        for part in range(parts):
            port = max(port, previous_issue) + operand + (psum if b and not part else 0)
            previous_issue = max(port, mxu)
            charge = b == 0 and part == (0 if fill_first else parts-1)
            mxu = previous_issue + fragment + fill*charge
        if b+1 < blocks:
            port += fetch
        port = max(port, mxu) + psum
    elapsed = (port+export)*outputs
    matrix = (k+fill)*outputs
    transfer = (blocks*(fetch+parts*operand+psum) + (blocks-1)*psum+export)*outputs
    traffic = dict(input=(1+width)*k*outputs, operand=(1+width)*k*outputs,
                   psum_write=4*width*blocks*outputs, psum_read=4*width*(blocks-1)*outputs,
                   output=4*n)
    return dict(shape=list(dims), tile=list(tile), traffic=traffic,
                cycles=dict(matrix=matrix, elapsed=elapsed, transfer=transfer, overlap=matrix+transfer-elapsed))


def frozen_run(spec, trials, variant=None):
    execute = ModelProfiles.execute
    nodes = {}
    cost = lru_cache(None)(lambda d,t,f,early: fragment_cost(spec,d,t,f,early))

    def fixed(planner, kernels, *, search_tiles=False):
        with ExitStack() as overrides:
            if kernels.mode == 'timing':
                for name, (graph, _, _) in planner.graphs.items():
                    def run(node, phases, tile=None, original=graph.execute_node, choices=trials[name]):
                        key = node['id']
                        choice = choices.get(key, {})
                        if 'selected_requested' in choice:
                            tile = choice['selected_requested']
                            if isinstance(tile, list):
                                tile = tuple(tile)
                        if 'selected_cmem' in choice:
                            cm = choice['selected_cmem']
                            tile = TPUGemmChoice(tile, cm['cmem_mode'], tuple(cm['cmem_groups_mn']))
                        original(node, phases, tile)
                        if key not in FFN:
                            return
                        _, calls, reps = phases[0]
                        dims, = {c.args for c in calls if c}
                        require(len(phases) == reps == 1 and tile.cmem_mode == 'bypass', 'unexpected FFN layout')
                        elapsed = node['local_compute_cycles']
                        if variant is None:
                            record = dict(tile=list(tile.mkn), shape=list(dims), elapsed=elapsed)
                        else:
                            gate, down, early = VARIANTS[variant]
                            whole = cost(dims, tile.mkn, tile.mkn[1], False)
                            require(whole['cycles']['elapsed'] == elapsed, f'{key} differs from native timing')
                            split = down if key == FFN[2] else gate
                            record = cost(dims, tile.mkn, 128 if split else tile.mkn[1], early)
                            node['local_compute_cycles'] = node['phases'][0]['cycles_per_wave'] = record['cycles']['elapsed']
                        require(nodes.setdefault(key, record) == record, f'inconsistent {key} across ranks')
                    overrides.enter_context(patch.object(graph, 'execute_node', run))
            return execute(planner, kernels, search_tiles=False)
    with patch.object(ModelProfiles, 'execute', fixed):
        report = native(spec, search=False)
    require(set(nodes) == set(FFN), 'missing FFN nodes')
    return report, nodes


def generate():
    spec = bw.load_hardware('tpu')
    production = native(spec)
    require(production['tile_search']['selected_policy'] == 'per_node', 'unexpected winning policy')
    trials = production['tile_search']['profile_trials']
    base = bw.replay(production, 'tpu')

    def paired(report, *, fixed=False):
        row = bw.replay(report, 'tpu')
        for key in ('mapping_hash', 'event_hash', 'stages_hash', 'traffic', 'active_chips'):
            require(row[key] == base[key], f'unpaired {key}')
        require(report['schedule'] == production['schedule'] and report['step_totals'] == production['step_totals'],
                'logical schedule or work changed')
        if fixed:
            for pid, profile in production['profiles'].items():
                for a,b in zip(profile['nodes'], report['profiles'][pid]['nodes'], strict=True):
                    for key in ('id', 'useful_macs', 'required_bytes', 'action_counts', 'private_memory'):
                        require(a[key] == b[key], f'{pid}/{a["id"]}: fixed policy changed {key}')
        return row

    variants = {}
    for name in VARIANTS:
        report, nodes = frozen_run(spec, trials, name)
        row = paired(report, fixed=True)
        require(name != 'frozen' or row == base, 'frozen report differs from tuned native model')
        variants[name] = dict(nodes=nodes, **row)
        print(name, row['mean_ms'], flush=True)
    config = json.loads((bw.ROOT/'configs/hardware/tpu_v4_reference.json').read_bytes())
    config['execution']['rules']['fill_drain'] = 'rows_plus_columns_minus_two'
    old = TPUSpec(config)
    fixed, nodes = frozen_run(old, trials)
    old_fixed = paired(fixed, fixed=True)
    retuned = native(old)
    old_retuned = paired(retuned)
    return dict(source=bw.snapshot(bw.ROOT), request=production['request'], stages=production['stages'],
                choices_sha256=digest(trials), baseline=base, variants=variants,
                fill_drain=dict(old_fixed=dict(nodes=nodes, **old_fixed), old_retuned=old_retuned,
                                old_retuned_policy=retuned['tile_search']['selected_policy'],
                                new_tuned=base))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    bw.write(args.output, generate())
