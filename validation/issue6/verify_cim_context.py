"""Audit actual CIM programming slots, cluster readiness and exposed load at wave boundaries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import verify_decode_bandwidth as bw
from src.core.tsp.simulator import TSPSimulator
from src.core.cim_tsp.hemisphere import HemisphereTiming
from src.core.cim_tsp.simulator import TSPCIMSimulator


def audit(shape):
    spec = bw.load_hardware('cim_tsp')
    sim = TSPCIMSimulator(spec)
    schedule = HemisphereTiming.schedule
    waves = []
    service = 0

    def observe(timer, tasks, programmed, switches, release, previous):
        nonlocal service
        pairs = defaultdict(Counter)
        for domain, slot in programmed:
            core = (slot % spec.cluster.macros) // spec.core.macros
            pair = (domain % 4 * spec.cluster.cores + core) // 2
            pairs[pair][domain,core] += 32
        transfer = timer.calendar.transfer
        ends = []

        def capture(size, at, resources, limit, label):
            end = transfer(size, at, resources, limit, label)
            if label == 'LW':
                ends.append((size, at, end))
            return end

        prior_end = timer.pipeline_free
        with patch.object(timer.calendar, 'transfer', capture):
            row = schedule(timer, tasks, programmed, switches, release, previous)
        at = row['load_start']
        ready = {}
        calls = iter(ends)
        if programmed:
            for _ in range(spec.macro_spec.context_bytes//32):
                for pair in range(10):
                    if not pairs[pair]:
                        at += 1
                        continue
                    size, start, end = next(calls)
                    if start != at or size != sum(pairs[pair].values()):
                        raise ValueError('Unexpected wordline/Core-pair service')
                    ready.update(dict.fromkeys(pairs[pair], end))
                    at = end
        if next(calls, None) is not None or at != row['load_end']:
            raise ValueError('Incomplete scan')
        # Actual transfer reservations exclude idle scan slots and fully blocked cycles.
        busy = sum(b-a for a,b,_,kind in timer.calendar.intervals if kind == 'LW')
        cluster = {d:max((t for (domain,_),t in ready.items() if domain==d), default=0)
                   for d in (task['domain'] for task in tasks)}
        released = row['load_wait_for_context_until']
        if row['pipeline_start'] != max(prior_end, at) or (programmed and released > row['load_start']):
            raise ValueError('Wave issued before release or programming completion')
        waves.append(dict(index=len(previous), cores_programmed=len(ready),
                          core_ready={f'{d}/{c}':t for (d,c),t in ready.items()},
                          cluster_ready=cluster, context_release=released, prior_wave_end=prior_end,
                          scan_start=row['load_start'], scan_end=at, lw_busy=busy-service,
                          lw_bytes=sum(size for size,_,_ in ends),
                          exposed_lw=row['pipeline_start']-prior_end, wave_start=row['pipeline_start'],
                          switch_cycles=bool(switches)*spec.execution['fixed_latency_cycles']['context_switch'],
                          idle_scan_tail=at-max(cluster.values()), wave_end=row['pipeline_end']))
        service = busy
        return row

    with patch.object(HemisphereTiming, 'schedule', observe):
        result = sim.simulate(*shape, mode='timing', load_overlap='background')
    serialized = sim.simulate(*shape, mode='timing', load_overlap='serialized')
    native = TSPSimulator(spec.native_reference_spec).simulate(*shape, mode='timing')
    timing = result['timing']
    wait = sum(w['exposed_lw'] for w in waves)
    if (sum(w['lw_bytes'] for w in waves) != result['counts']['mem_read_weight_bytes'] or
            wait != timing['elapsed_cycles']['by_stage']['load_wait'] or
            result['counts'] != serialized['counts']):
        raise ValueError('CIM programming, scheduling or work conservation discrepancy')
    nt = native['timing']
    tiles = native['schedule']['tiles']
    return dict(shape=shape, cim_cycles=timing['total_cycles'], serialized_cycles=serialized['timing']['total_cycles'],
                lw_scan=timing['load_elapsed_cycles_sum'], lw_busy=service, lw_exposed=wait,
                native_cycles=nt['total_cycles'], native_lw_service=nt['weight_load_cycles'],
                native_lw_exposed=nt['weight_load_stall_cycles'], native_elapsed=nt['elapsed_cycles']['by_stage'],
                native_first_two=[{k:t[k] for k in ('install_start','install_tail_cycle','first_acc_cycle','pipeline_end')}
                                  for t in tiles[:2]], waves=waves)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = {key:audit(shape) for key,shape in [('cold_partial',(1,320,640)),('cold_full',(1,320,5120)),
                                               ('consecutive',(1,640,5120)),('gate',(1,8192,3584))]}
    bw.write(args.output, dict(source=bw.snapshot(bw.ROOT), cases=cases))
