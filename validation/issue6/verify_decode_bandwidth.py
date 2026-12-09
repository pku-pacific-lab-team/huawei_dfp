"""Replay single-sequence LLaMA Decode under explicit bandwidth counterfactuals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from decode_provenance import atomic_write as write, generator_hashes
from src.hardware.tpu import TPUSpec
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.llama_model import run_llama_model
from src.system.placement import compact_full_stages, place, replay_capacity
from src.system.replay import Replay
from src.system.report import snapshot
from src.system.topology import digest, load_config


LOCAL = {
    'ascend': ['hbm', 'l2', 'l1_l0a', 'l1_l0b', 'l0c_ub', 'ub_read_write', 'hbm+l2'],
    'tpu': ['hbm', 'vmem', 'cmem_read', 'cmem_write', 'hbm+vmem'],
    'tsp': ['mem_read', 'mem_write', 'streams', 'mem_read+mem_write+streams'],
    'cim_tsp': ['mem_read', 'mem_write', 'streams', 'mem_read+mem_write+streams', 'writer'],
}
ACTIVE = dict(ascend=3, tpu=3, tsp=330, cim_tsp=330)


def adjust(record, factor):
    value = record['value'] * factor
    record['value'] = int(value) if value == int(value) else value


def hardware(arch, knobs, factor, temp):
    spec = load_hardware(arch)
    folder = None
    if not knobs:
        return spec, folder
    if arch == 'ascend':
        config = deepcopy(spec.config)
        for name in knobs:
            if name == 'ub_read_write':
                folder = Path(temp)
                execution = folder / 'execution'
                execution.mkdir()
                original = ROOT / 'configs/execution'
                vector = json.loads((original / 'vector.json').read_bytes())
                for direction in ('read', 'write'):
                    adjust(vector['parameters'][f'ascend_ub_{direction}_bpc'], factor)
                (execution / 'vector.json').write_text(json.dumps(vector), encoding='utf8')
                (execution / 'blocks.json').write_bytes((original / 'blocks.json').read_bytes())
            elif name in ('hbm', 'l2'):
                key = 'hbm_bandwidth_bytes_per_second' if name == 'hbm' else 'l2_bytes_per_cycle'
                adjust(config['chip'][key], factor)
            else:
                adjust(config['transfers'][name], factor)
        return type(spec)(config), folder
    if arch == 'tpu':
        config = json.loads((ROOT / 'configs/hardware/tpu_v4_reference.json').read_bytes())
        for name in knobs:
            adjust(config['parameters'][name + '_bandwidth_bytes_per_second'], factor)
        return TPUSpec(config), folder
    if arch == 'cim_tsp' and knobs == ['writer']:
        # Probe the service rate only. Keep the reviewed writer/plane geometry.
        values = dict(spec.values)
        values['int32_writer_bpc'] = int(values['int32_writer_bpc'] * factor)
        spec.values = type(spec.values)(values)
        return spec, folder
    config = deepcopy(spec.config if arch == 'tsp' else spec._config)
    native = config if arch == 'tsp' else config['_native_reference_config']
    for name in knobs:
        key = 'streams_per_direction' if name == 'streams' else name + '_bpc'
        adjust(native['parameters'][key], factor)
    return type(spec)(config), folder


def middle_block(report, hz):
    """Average the two layer-40 block profiles, one slowest rank per step."""
    chips = [c for c in report['chips'] if c['layers'][0] <= 40 < c['layers'][1]]
    durations = Counter()
    ranks = []
    for step in range(2):
        def profile(chip):
            return report['profiles'][chip['steps'][step]['block']]
        chip = max(chips, key=lambda c: profile(c)['local_compute_cycles'])
        ranks.append(chip['rank'])
        for node in profile(chip)['nodes']:
            durations[node['id']] += node['local_compute_cycles'] * 1e6 / (2 * hz)
    return dict(ranks=ranks, operator_us=dict(durations))


def replay(report, arch, scenario='baseline', factor=1):
    config = load_config(arch)
    knobs = scenario.split('+')
    if 'links' in knobs:
        for record in config['bandwidth'].values():
            adjust(record, factor)
    for label, key in [('endpoint', 'endpoint_gbps'), ('c2c_sram', 'sram_direction_gbps'),
                       ('flight', 'flight_ns')]:
        if label in knobs:
            adjust(config['parameters'][key], factor)
    fabric, mapping, placement = place(report, config)
    events = report['communication_events']
    run = Replay(report, events, fabric, mapping).run(lambda _: None)
    cap = replay_capacity(report, mapping, fabric, events, run)
    steps = [step['system_ns'] / 1e6 for step in run['steps']]
    assert len(steps) == 2 and abs(sum(steps) - run['system_ns'] / 1e6) < 1e-7
    assert len(mapping) == ACTIVE[arch] and 0 < cap['peak_utilization'] <= 1
    return dict(steps_ms=steps, mean_ms=sum(steps)/2,
                local_ms=run['zero_network_cycles'] * 500 / run['clock_hz'],
                frame_byte_hops=run['frame_byte_hops'], traffic=run['totals'],
                peak_capacity_fraction=cap['peak_utilization'], active_chips=len(mapping),
                mapping_hash=placement['mapping_hash'], event_hash=digest(events),
                stages_hash=digest(report['stages']), **middle_block(report, run['clock_hz']))


def cases(arch, local, factor):
    with TemporaryDirectory() as temp:
        spec, folder = hardware(arch, local.split('+') if local else [], factor, temp)
        report = run_llama_model(DecodeRequest(1, 4096, 2), arch, spec,
                                 stages=compact_full_stages('llama3_70b', arch),
                                 auto_tile=True, config_dir=folder)
    if local:
        return {f'{local}@{factor:g}': replay(report, arch)}
    rows = {'baseline': replay(report, arch)}
    network = ['links', 'endpoint', 'links+endpoint']
    if arch.startswith('tsp'):
        network += ['c2c_sram', 'links+endpoint+c2c_sram']
    for name in network:
        for ratio in (0.5, 2):
            rows[f'{name}@{ratio:g}'] = replay(report, arch, name, ratio)
    rows['flight@0.5'] = replay(report, arch, 'flight', 0.5)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions enabled (remove -O)")
    source = snapshot(ROOT)
    out = ROOT / 'results/issue6' / ('decode-bandwidth-' + source['source_sha256'][:12])
    out.mkdir(parents=True, exist_ok=True)
    results = {a: {} for a in LOCAL}
    jobs = [(a, '', 1) for a in LOCAL]
    for arch, names in LOCAL.items():
        for name in names:
            for factor in (2, 0.5):
                # A CIM reference requires at least 16 streams per plane.
                if arch == 'cim_tsp' and 'streams' in name and factor < 1:
                    continue
                jobs.append((arch, name, factor))
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(cases, *job): job for job in jobs}
        for future in as_completed(futures):
            arch, name, factor = futures[future]
            results[arch].update(future.result())
            print(arch, name or 'baseline and network', factor, flush=True)
            write(out / f'{arch}.json', results[arch])
    for rows in results.values():
        for key in ('mapping_hash', 'event_hash', 'stages_hash', 'active_chips'):
            assert len({row[key] for row in rows.values()}) == 1
    assert snapshot(ROOT)['source_sha256'] == source['source_sha256']
    write(out / 'audit.json', dict(source=source, generators=generator_hashes('bandwidth'), model='llama3_70b', scope='full',
          batch=1, initial_kv=4096, steps=2, auto_tile=True, cases=results))
    print(out / 'audit.json')


if __name__ == '__main__':
    main()
