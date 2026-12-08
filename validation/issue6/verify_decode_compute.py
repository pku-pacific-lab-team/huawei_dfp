"""Arithmetic service and first-result latency controls for single-sequence Decode."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from fractions import Fraction
import json
from math import ceil, isclose
from types import MappingProxyType
from unittest.mock import patch

import verify_decode_bandwidth as bandwidth
from src.core.tsp import simulator as native
from src.core.tsp_cim.hemisphere import HemisphereTiming
from src.core.tsp_cim.simulator import TSPCIMSimulator
from src.hardware.tpu import TPUSpec
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.llama_model import run_llama_model
from src.system.placement import compact_full_stages
from src.system.report import snapshot
from src.system.topology import load_config


def model(arch, spec):
    return run_llama_model(DecodeRequest(1, 4096, 2), arch, spec,
                           stages=compact_full_stages('llama3_70b', arch), auto_tile=True)


def hardware(arch, name, factor):
    spec = load_hardware(arch)
    settings = {}
    if name != 'baseline' and arch == 'ascend':
        config = deepcopy(spec.config)
        unit, key = ('cube', 'macs_per_cycle') if name == 'matrix' else ('vector', 'base_ops_per_cycle')
        bandwidth.adjust(config[unit][key], factor)
        settings[key] = config[unit][key]['value']
        spec = type(spec)(config)
    elif name != 'baseline' and arch == 'tpu':
        config = json.loads((bandwidth.ROOT / 'configs/hardware/tpu_v4_reference.json').read_bytes())
        keys = ['vector_base_ops_per_cycle'] if name == 'vector' else ['int8_macs_per_cell_cycle']
        if name == 'matrix+vmem':
            keys.append('vmem_bandwidth_bytes_per_second')
        for key in keys:
            bandwidth.adjust(config['parameters'][key], factor)
            settings[key] = config['parameters'][key]['value']
        spec = TPUSpec(config)
    elif name == 'vector' or arch == 'tsp' and name in ('row_ii', 'first_result'):
        config = deepcopy(spec.config if arch == 'tsp' else spec._config)
        native = config if arch == 'tsp' else config['_native_reference_config']
        key = {'vector': 'vxm_base_ops_per_cycle', 'row_ii': 'mxm_row_ii',
               'first_result': 'mxm_first_cycles'}[name]
        bandwidth.adjust(native['parameters'][key], factor if name == 'vector' else 1/factor)
        settings[key] = native['parameters'][key]['value']
        spec = type(spec)(config)
    elif arch == 'tsp_cim' and name in ('macro_service', 'steady_only'):
        # Hypothetical timing only. The reviewed INT8 Macro always takes 8 beats.
        macro = spec.macro_spec
        base = macro.values['input_ii_cycles']
        new = int(base / factor)
        macro.values = MappingProxyType({**macro.values, 'input_ii_cycles': new})
        settings['input_ii_cycles'] = new
        if name == 'steady_only':
            # The scheduler adds macro II + local_pipeline once to each wave's
            # first row. Hold that sum fixed; only subsequent II and the shared
            # bandwidth reservations computed from II respond to this control.
            spec.execution['fixed_latency_cycles']['local_pipeline'] += base - new
        settings['local_pipeline'] = spec.execution['fixed_latency_cycles']['local_pipeline']
    else:
        assert name == 'baseline'
    return spec, settings


@contextmanager
def baseline_row_reservation(arch, spec):
    """Hold only the MEM/stream reservation rate per active cycle at baseline."""
    if arch == 'tsp':
        # Native port reservations are now derived from transfer sizes and
        # service bandwidths, independently of the MXM issue interval.
        yield
    else:
        schedule = HemisphereTiming.schedule

        def fixed(timing, tasks, *args):
            reserve = timing.calendar.reserve
            write_bytes = sum(4 * task['n'] for task in tasks)

            def book(start, end, rates, label):
                if label == 'row_pipeline':
                    new_ii = Fraction(write_bytes) / rates['mem_write']
                    # ceil-quantized service bound is at least the reference
                    # 8-cycle macro II; other II constraints stay identical.
                    old_ii = max(8, new_ii)
                    rates = {key: value * new_ii / old_ii for key, value in rates.items()}
                return reserve(start, end, rates, label)

            with patch.object(timing.calendar, 'reserve', book):
                return schedule(timing, tasks, *args)

        with patch.object(HemisphereTiming, 'schedule', fixed):
            yield


def experiment(arch, scenario, factor):
    name = scenario.removesuffix('_fixed_reservation')
    spec, settings = hardware(arch, name, factor)
    fixed = name != scenario
    control = baseline_row_reservation(arch, spec) if fixed else nullcontext()
    with control:
        report = model(arch, spec)
        row = bandwidth.replay(report, arch)
        if arch.startswith('tsp'):
            # TP4 intermediate FFN gate: 28672 / 4 ranks / 2 hemispheres.
            gemm = native.TSPSimulator(spec) if arch == 'tsp' else TSPCIMSimulator(spec)
            gate = gemm.simulate(1, 8192, 3584, mode='timing')
            timing = gate['timing']
            cycles = timing['total_cycles']
            assert isclose(cycles / 900, row['operator_us']['ffn.gate'])
            row['gate_probe'] = dict(mkn=[1, 8192, 3584], cycles=cycles,
                load_wait_cycles=timing['weight_load_stall_cycles'] if arch == 'tsp'
                else cycles - sum(w['pipeline_cycles'] for w in gate['schedule']['waves']))
    step_macs = [s['executed_useful_macs'] for s in report['step_totals']]
    row.update(settings=settings, executed_macs=step_macs, baseline_reservation_control=fixed)
    rows = {'baseline' if scenario == 'baseline' else f'{scenario}@{factor:g}': row}
    if scenario == 'baseline' and arch.startswith('tsp'):
        for ratio in (0.5, 2):
            config = load_config(arch)
            record = config['parameters']['reduce_adds_ns']
            bandwidth.adjust(record, ratio)
            with patch.object(bandwidth, 'load_config', return_value=config):
                rows[f'network_reduce@{ratio:g}'] = dict(**bandwidth.replay(report, arch),
                    settings={'reduce_adds_ns': record['value']}, executed_macs=step_macs)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions enabled (remove -O)")
    source = snapshot(bandwidth.ROOT)
    fingerprint = source['source_sha256'][:12]
    folder = bandwidth.ROOT / 'results/issue6'
    out = folder / ('decode-compute-' + fingerprint)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(arch, 'baseline', 1) for arch in bandwidth.ACTIVE]
    jobs.extend((arch, 'vector', rate) for arch in bandwidth.ACTIVE for rate in (0.5, 2))
    jobs.extend((arch, 'matrix', rate) for arch in ('ascend', 'tpu') for rate in (0.5, 2))
    jobs.extend([('tpu', 'matrix+vmem', 2), ('tsp', 'row_ii', 0.5),
                 ('tsp', 'first_result', 2), ('tsp', 'first_result', 0.5),
                 ('tsp_cim', 'macro_service', 2), ('tsp_cim', 'macro_service', 0.5),
                 ('tsp_cim', 'steady_only', 2)])
    jobs.extend([('tsp', 'baseline_fixed_reservation', 1), ('tsp_cim', 'baseline_fixed_reservation', 1),
                 ('tsp', 'row_ii_fixed_reservation', 0.5), ('tsp_cim', 'macro_service_fixed_reservation', 2),
                 ('tsp_cim', 'steady_only_fixed_reservation', 2)])
    results = {arch: {} for arch in bandwidth.ACTIVE}
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(experiment, *job): job for job in jobs}
        for future in as_completed(futures):
            arch, name, rate = futures[future]
            results[arch].update(future.result())
            print(arch, name, rate, flush=True)
    bandwidth_path = folder / ('decode-bandwidth-' + fingerprint) / 'audit.json'
    previous = json.loads(bandwidth_path.read_bytes()) if bandwidth_path.exists() else None
    for arch, rows in results.items():
        baseline = rows['baseline']
        for row in rows.values():
            for key in ('stages_hash', 'mapping_hash', 'event_hash', 'traffic', 'executed_macs'):
                assert row[key] == baseline[key], (arch, key)
        if arch.startswith('tsp'):
            identity = rows['baseline_fixed_reservation@1']
            assert identity['steps_ms'] == baseline['steps_ms']
            assert identity['gate_probe'] == baseline['gate_probe']
        if previous:
            if previous.get('generators') != bandwidth.generator_hashes('bandwidth'):
                raise ValueError('Stale bandwidth experiment generator')
            assert previous['source']['source_sha256'] == source['source_sha256']
            assert previous['cases'][arch]['baseline']['steps_ms'] == baseline['steps_ms']
    assert snapshot(bandwidth.ROOT)['source_sha256'] == source['source_sha256']
    bandwidth.write(out / 'audit.json', dict(source=source, generators=bandwidth.generator_hashes('compute'), model='llama3_70b', scope='full',
                    batch=1, initial_kv=4096, steps=2, auto_tile=True,
                    bandwidth_baselines_cross_checked=bool(previous), cases=results))
    print(out / 'audit.json')


if __name__ == '__main__':
    main()
