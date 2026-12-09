"""Paired full/backbone bandwidth and arithmetic sweeps over the Issue 6 placements."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gc
import json

import verify_decode_bandwidth as bw
import verify_decode_compute as compute
from decode_provenance import cached_row, require_row, seal, generator_hashes
from src.models.config import DecodeRequest
from src.models.deepseek_model import R1Profiles, run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_chart import ARCHITECTURES, system_latency_charts
from src.system.placement import place, replay_capacity
from src.system.replay import Replay
from src.system.report import snapshot
from src.system.spread import SCENARIOS, SEEDS
from src.system.topology import digest, load_config

ROOT = bw.ROOT / 'results/issue6'
SCOPES = ('full', 'backbone')
MODELS = ('llama3_70b', 'deepseek_r1')


@lru_cache(maxsize=1)
def current_source():
    return snapshot(bw.ROOT)['source_sha256']


@lru_cache(maxsize=2)
def reference_run(scope):
    expected = {f'{a}/{m}' for a in bw.ACTIVE for m in MODELS}
    for run in sorted((ROOT/scope).glob('20*'), reverse=True):
        evidence = run/'acceptance.json'
        if evidence.exists():
            audit = read(evidence)
            cases = audit.get('cases', {})
            if (audit.get('passed') is True and audit.get('scope') == scope and audit.get('run_id') == run.name
                    and set(cases) == expected and all(c.get('source_sha256') == current_source()
                    and c.get('status') == 'passed' for c in cases.values())):
                with (run/'summary.csv').open(encoding='utf8', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                if (len(rows) == len(expected) and {f"{r['architecture']}/{r['model']}" for r in rows} == expected
                        and all(r['scope'] == scope and r['auto_tile'] == 'True' for r in rows)):
                    return run
    raise FileNotFoundError(f'Generate a same-source reference with python scripts/verify_issue6.py --scope {scope}')


@lru_cache(maxsize=16)
def reference(scope, arch, model):
    run = reference_run(scope)
    evidence = read(run/'acceptance.json')['cases'][f'{arch}/{model}']
    raw = (run/arch/model/'system.json').read_bytes()
    case_hash = sha256(raw).hexdigest()
    if case_hash != evidence['system_sha256']:
        raise ValueError(f'Changed accepted case: {run.name}/{arch}/{model}')
    case = json.loads(raw)
    request = dict(batch=1,decode_steps=2,sequence_length=4096 if model=='llama3_70b' else 131072)
    if (case['request'] != request or case['summary']['auto_tile'] is not True or
            case['provenance']['source_sha256'] != current_source() or case['provenance']['run_id'] != run.name):
        raise ValueError(f'Incompatible reference: {run.name}/{arch}/{model}')
    return {k: case[k] for k in ('stages','request','placement','summary','provenance')} | {
        'samples': case.get('route_scenarios', []), 'case_sha256': case_hash, 'run_id': run.name}


def inputs(ref, kind, model, scope, arch, label, index):
    sample = ref['samples'][index] if ref['samples'] else {}
    return dict(kind=kind, source=ref['provenance']['source_sha256'], generators=generator_hashes('coverage'),
                run_id=ref['run_id'], case_sha256=ref['case_sha256'], request=ref['request'], model=model,
                scope=scope, arch=arch, label=label, route=index, scenario=sample.get('scenario'), seed=sample.get('seed'))


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def reuse_profiles():
    """A local timing profile is keyed by the simulator's shape and reserved bytes.

    Cache only within one hardware configuration, model, scope and request.
    The regular simulator still builds each route and chooses its tile policy.
    ModelProfiles.evaluate pops trial details from nodes, so detach those dicts.
    """
    cache = {}
    def execute(planner, kernels, *, search_tiles=False):
        profiles = {}
        for key, name in planner.by_key.items():
            lookup = (key, kernels.mode, search_tiles)
            if lookup not in cache:
                graph, location, remaining = planner.graphs[name]
                graph.k = kernels
                row = planner.checked(lambda: graph.execute(search_tiles=search_tiles), location, remaining)
                cache[lookup] = dict(row, nodes=[dict(node) for node in row['nodes']],
                                     other_resident_bytes_per_unit=graph.reserved)
            data = cache[lookup]
            profiles[name] = dict(data, nodes=[dict(node) for node in data['nodes']])
        return profiles
    with patch.object(R1Profiles, 'execute', execute):
        yield


def simulate(model, scope, arch, spec, folder, ref, index):
    request = DecodeRequest(**ref['request'])
    kw = dict(stages=ref['stages'], backbone=scope=='backbone', auto_tile=True, config_dir=folder)
    if model == 'llama3_70b':
        report = run_llama_model(request, arch, spec, **kw)
        trace = []
    else:
        trace = ref['samples'][index]['trace']
        overrides = [dict(step=t['step'], layer=t['layer'], assignments=[t['experts']]) for t in trace]
        report = run_deepseek_model(request, arch, spec, **kw,
                         routing=dict(assignments=overrides[0]['assignments'], overrides=overrides))
        expected = {f"step.{t['step']}/layer.{t['layer']}": [t['experts']] for t in trace}
        assert {k: v['assignments'] for k,v in report['routing'].items()} == expected
    assert report['request'] == ref['request'] and report['stages'] == ref['stages']
    assert report['effective_lengths'] == [request.sequence_length+1, request.sequence_length+2]
    return report, digest(trace)


def network_config(arch, name, factor):
    cfg = load_config(arch)
    for knob in name.split('+'):
        if knob == 'links':
            for value in cfg['bandwidth'].values():
                bw.adjust(value, factor)
        elif knob != 'baseline':
            key = {'endpoint':'endpoint_gbps', 'flight':'flight_ns', 'c2c_sram':'sram_direction_gbps',
                   'network_reduce':'reduce_adds_ns'}[knob]
            bw.adjust(cfg['parameters'][key], factor)
    return cfg


def replay(report, ref, arch, name, factor):
    cfg = network_config(arch, name, factor)
    events = report['communication_events']
    fabric, mapping, position = place(report, cfg)
    assert position['mapping_hash'] == ref['placement']['mapping_hash']
    assert position['topology_hash'] == ref['placement']['topology_hash']
    assert len(mapping) == ref['summary']['active_chips']
    run = Replay(report, events, fabric, mapping).run(lambda _: None)
    cap = replay_capacity(report, mapping, fabric, events, run)
    steps = [s['system_ns']/1e6 for s in run['steps']]
    assert len(steps) == 2 and abs(sum(steps)-run['system_ns']/1e6)<1e-7
    assert 0 < cap['peak_utilization'] <= 1
    return dict(steps_ms=steps, mean_ms=fmean(steps), local_ms=run['zero_network_cycles']*500/run['clock_hz'],
                traffic=run['totals'], mapping_hash=position['mapping_hash'],
                active_chips=len(mapping), peak_capacity_fraction=cap['peak_utilization'])


def is_network(name):
    return name.split('@')[0].split('+')[0] in ('baseline','links','endpoint','c2c_sram','flight','network_reduce')


def controls(arch, previous):
    # Exactly the published LLaMA controls, including the TSP reservation identities.
    return sorted(set(previous['bandwidth']['cases'][arch]) | set(previous['compute']['cases'][arch]))


def split_label(name):
    if name == 'baseline':
        return name, 1
    key, rate = name.split('@')
    return key, float(rate)


def local_config(arch, label, temp):
    first, factor = split_label(label)
    if first in bw.LOCAL[arch]:
        return bw.hardware(arch, first.split('+'), factor, temp)
    name = 'baseline' if is_network(label) else first.removesuffix('_fixed_reservation')
    return compute.hardware(arch, name, factor)[0], None


def job(root, model, scope, arch, tests, indices):
    root = Path(root)
    ref = reference(scope, arch, model)
    path = root/'rows'/model/scope/arch
    path.mkdir(parents=True, exist_ok=True)
    pending = {i:[s for s in tests if cached_row(path/f'{s}-{i:02}.json',
                  inputs(ref,'row',model,scope,arch,s,i)) is None] for i in indices}
    if not any(pending.values()):
        return
    first, _ = split_label(tests[0])
    network = is_network(tests[0])
    fixed = first.endswith('_fixed_reservation')
    with TemporaryDirectory() as temp:
        spec, folder = local_config(arch,tests[0],temp)
        with (compute.baseline_row_reservation(arch, spec) if fixed else nullcontext()), reuse_profiles():
            for index, missing in pending.items():
                if not missing:
                    continue
                r, trace_hash = simulate(model, scope, arch, spec, folder, ref, index)
                sample = ref['samples'][index] if ref['samples'] else {}
                metadata = dict(trace_hash=trace_hash, scenario=sample.get('scenario'), seed=sample.get('seed'),
                    stage_hash=digest(r['stages']), event_hash=digest(r['communication_events']),
                    macs=[s['executed_useful_macs'] for s in r['step_totals']], policy=r['tile_search']['selected_policy'])
                for label in missing:
                    name, scale = split_label(label) if network else ('baseline', 1)
                    row = replay(r, ref, arch, name, scale)
                    bw.write(path/f'{label}-{index:02}.json', seal(dict(**metadata, **row, test=label, route=index),
                             inputs(ref,'row',model,scope,arch,label,index)))
                del r
                gc.collect()


def operator_steps(r, clock):
    if r['model']=='llama3_70b':
        return dict(layer=40, **bw.middle_block(r,clock))
    # Independent invocations may overlap. Preserve each invocation and its
    # slowest local rank, rather than adding times across experts or TP ranks.
    out = []
    for step in range(2):
        prefix=f'step.{step}/layer.30/'
        invocations={}
        for chip in r['chips']:
            for name, pid in chip['steps'][step]['runs'].items():
                if name.startswith(prefix):
                    profile=r['profiles'][pid]
                    key=name[len(prefix):]
                    if key not in invocations or profile['local_compute_cycles']>invocations[key][0]:
                        invocations[key]=(profile['local_compute_cycles'],chip['chip_id'],profile)
        assert {'block','router','combine'} <= invocations.keys()
        out.append({k:dict(rank=rank,operator_us={n['id']:n['local_compute_cycles']*1e6/clock
                    for n in profile['nodes']}) for k,(_,rank,profile) in invocations.items()})
    return dict(layer=30,steps=out)


def direct_probe(root, model, scope, arch, tests, indices):
    ref=reference(scope,arch,model)
    index=15 if ref['samples'] else 0
    path=Path(root)/'probes'/model/scope/arch
    path.mkdir(parents=True,exist_ok=True)
    missing=[s for s in tests if cached_row(path/f'{s}.json', inputs(ref,'probe',model,scope,arch,s,index)) is None]
    if not missing:
        return
    fixed=split_label(tests[0])[0].endswith('_fixed_reservation')
    with TemporaryDirectory() as temp:
        spec,folder=local_config(arch,tests[0],temp)
        with compute.baseline_row_reservation(arch,spec) if fixed else nullcontext():
            r,trace_hash=simulate(model,scope,arch,spec,folder,ref,index)
        hw=r['configuration']['hardware']
        hw=hw.get('shared_system',hw)
        hz=hw.get('clock_hz') or (hw.get('clock_freq_ghz') or hw['clock_ghz'])*1e9
        ops=operator_steps(r,hz)
        for label in missing:
            name,factor=split_label(label) if is_network(label) else ('baseline',1)
            row=replay(r,ref,arch,name,factor)
            bw.write(path/f'{label}.json',seal(dict(**row,trace_hash=trace_hash,route=index,
                event_hash=digest(r['communication_events']),policy=r['tile_search']['selected_policy'],
                operators=ops if not is_network(label) or label=='baseline' else 'baseline'),
                inputs(ref,'probe',model,scope,arch,label,index)))


def sources():
    source = snapshot(bw.ROOT)
    prefix = source['source_sha256'][:12]
    old = {kind:read(ROOT/f'decode-{kind}-{prefix}'/'audit.json') for kind in ('bandwidth','compute')}
    for kind, audit in old.items():
        if audit['source']['source_sha256'] != source['source_sha256'] or audit.get('generators') != generator_hashes(kind):
            raise ValueError(f'Regenerate stale {kind} audit with verify_decode_{kind}.py')
    return source, old, ROOT/f'decode-coverage-{prefix}'


def work(root, old, scopes, models, arches):
    jobs = []
    for model in models:
        for scope in scopes:
            if (model,scope) == ('llama3_70b','full'):
                continue
            indices = list(range(16 if model=='deepseek_r1' else 1))
            for arch in arches:
                labels = controls(arch, old)
                net = [k for k in labels if is_network(k)]
                # Multiple routes share only pure local kernel results; the
                # physical network is always replayed for each individual route.
                for start in range(0,len(indices),2):
                    jobs.append((str(root),model,scope,arch,net,indices[start:start+2]))
                for k in labels:
                    if k not in net:
                        jobs.append((str(root),model,scope,arch,[k],indices))
    return jobs


def summarize(root, old, src):
    results = {}
    trace_index = {}
    verified_rows = probe_count = 0
    for model in MODELS:
        for scope in ('full','backbone'):
            traces = 16 if model=='deepseek_r1' else 1
            archived = (model,scope)==('llama3_70b','full')
            group = results[f'{model}/{scope}'] = {}
            for arch in bw.ACTIVE:
                ref = reference(scope,arch,model)
                stage_hash = digest(ref['stages'])
                layout=dict(model=model,model_scope=scope,stages=ref['stages'],
                            chips=[dict(chip_id=i) for st in ref['stages'] for i in st['chips']])
                _,_,position=place(layout,load_config(arch))
                for key in ('topology_hash','mapping_hash','active_chips'):
                    assert position[key]==ref['placement'][key]
                samples = ref['samples']
                if samples:
                    assert [(s['scenario'],s['seed']) for s in samples]==[(s,i) for s in SCENARIOS for i in SEEDS]
                    signatures=[digest(s['trace']) for s in samples]
                    assert trace_index.setdefault(scope,signatures)==signatures
                else:
                    signatures=[digest([])]
                group[arch]={}
                path=root/'rows'/model/scope/arch
                base=[]
                for label in ['baseline',*(s for s in controls(arch,old) if s!='baseline')]:
                    if archived:
                        records=[old['compute']['cases'][arch].get(label) or old['bandwidth']['cases'][arch][label]]
                    else:
                        records=[require_row(path/f'{label}-{i:02}.json', inputs(ref,'row',model,scope,arch,label,i))
                                 for i in range(traces)]
                    if label=='baseline':
                        base=records
                        for i, row in enumerate(base):
                            expected = (samples[i] if samples else ref['summary'])['system_us_per_step'] / 1000
                            if abs(row['mean_ms'] - expected) > 1e-7:
                                raise ValueError(f'Baseline differs from accepted replay: {model}/{scope}/{arch}/{i}')
                    for i,row in enumerate(records):
                        assert row['active_chips']==ref['summary']['active_chips']
                        assert row['mapping_hash']==ref['placement']['mapping_hash']
                        assert 0 < row['peak_capacity_fraction'] <= 1
                        assert row['mean_ms']==fmean(row['steps_ms']) and len(row['steps_ms'])==2
                        assert row['event_hash']==base[i]['event_hash']
                        assert row['traffic']==base[i]['traffic'], (model,scope,arch,label,i,'physical traffic')
                        if label.startswith('baseline_fixed_reservation'):
                            assert row['steps_ms']==base[i]['steps_ms']
                        if is_network(label):
                            assert row['local_ms']==base[i]['local_ms']
                        if archived:
                            assert row['stages_hash'] == stage_hash
                        else:
                            assert row['route']==i and row['test']==label and row['trace_hash']==signatures[i]
                            assert row['stage_hash']==stage_hash and row['macs']==base[i]['macs']
                            assert (row['scenario'],row['seed'])==((samples[i]['scenario'],samples[i]['seed']) if samples else (None,None))
                    if not archived:
                        idx = 15 if samples else 0
                        probe=require_row(root/'probes'/model/scope/arch/f'{label}.json',
                                          inputs(ref,'probe',model,scope,arch,label,idx))
                        check=records[probe['route']]
                        for key in ('steps_ms','traffic','peak_capacity_fraction','local_ms','mapping_hash','trace_hash','event_hash','policy'):
                            assert probe[key]==check[key], (model,scope,arch,label,'uncached',key)
                        probe_count+=1
                    times=[r['mean_ms'] for r in records]
                    base_mean=fmean(r['mean_ms'] for r in base)
                    paired=[100*(1-t/b['mean_ms']) for t,b in zip(times,base,strict=True)]
                    group[arch][label]=dict(active_chips=records[0]['active_chips'],n=traces,mean_ms=fmean(times),
                        min_ms=min(times),max_ms=max(times),reduction_pct=100*(1-fmean(times)/base_mean),
                        paired_min_pct=min(paired),paired_max_pct=max(paired),
                        local_ms=fmean(r['local_ms'] for r in records),
                        peak_capacity_fraction=max(r['peak_capacity_fraction'] for r in records),
                        route_means_ms=times)
                    verified_rows+=len(times)
            if model=='deepseek_r1':
                for arch in bw.ACTIVE:
                    ref=reference(scope,arch,model)
                    full=reference('full',arch,model)
                    for s,f in zip(ref['samples'],full['samples'],strict=True):
                        assert s['trace']==[t for t in f['trace'] if scope=='full' or 30<=t['layer']<=33]
    # Hash the actual validation implementations separately from the simulator snapshot.
    scripts={p.name:sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in
             [Path(__file__), Path(bw.__file__), Path(compute.__file__)]}
    audit=dict(source=src,validation_sha256=scripts,generators=generator_hashes("coverage"),reference_runs={s:reference_run(s).name for s in SCOPES},scope='single request',
               batch=1,decode_steps=2,auto_tile=True,initial_kv=dict(llama3_70b=4096,deepseek_r1=131072),
               distinct_cases_verified=verified_rows,independent_uncached_probes=probe_count,
               paired_trace_hashes=trace_index,results=results)
    bw.write(root/'audit.json',audit)
    render_comparison(root, audit)
    return audit


def write_baseline_charts(root, audit):
    if audit['auto_tile'] is not True or audit['batch'] != 1 or audit['decode_steps'] != 2:
        raise ValueError('Expected the single-sequence, two-step auto-tiling audit')
    rows = {'backbone': [], 'full': []}
    layers = {}
    for model in MODELS:
        counts = {}
        for scope, chart_rows in rows.items():
            # The accepted reference supplies the stage boundaries only.
            run = root.parent / scope / audit['reference_runs'][scope]
            stages = read(run / 'ascend' / model / 'system.json')['stages']
            counts[scope] = stages[-1]['layers'][1] - stages[0]['layers'][0]
            for arch in ARCHITECTURES:
                baseline = audit['results'][f'{model}/{scope}'][arch]['baseline']
                count = 16 if model == 'deepseek_r1' else 1
                times = baseline['route_means_ms']
                if len(times) != count or baseline['n'] != count or fmean(times) != baseline['mean_ms']:
                    raise ValueError(f'Inconsistent baseline for {model}/{scope}/{arch}')
                chart_rows.append(dict(architecture=arch, model=model, scope=scope, auto_tile=True,
                                       route_sample_count=count if model == 'deepseek_r1' else 0,
                                       system_us_per_step=baseline['mean_ms'] * 1000))
        layers[model] = counts['backbone'], counts['full']
    source = audit['source']['source_sha256']
    provenance = [f'audit.json {source} {scope}/baseline' for scope in rows]
    charts = system_latency_charts(rows['backbone'], rows['full'], layers, provenance)
    for filename, svg in charts.items():
        (root / f'{Path(filename).stem}_auto_tile.svg').write_text(svg, encoding='utf8')


def render_comparison(root, audit):
    write_baseline_charts(root, audit)
    titles={'ascend':'Ascend 910','tpu':'TPU v4','tsp':'原生 TSP','cim_tsp':'CIM-TSP'}
    terms={'hbm':'HBM','l2':'L2','l1_l0a':'L1 → L0A','l1_l0b':'L1 → L0B','l0c_ub':'L0C → UB',
           'ub_read_write':'UB 读写','vmem':'VMEM','cmem_read':'CMEM 读','cmem_write':'CMEM 写',
           'mem_read':'MEM 读','mem_write':'MEM 写','streams':'每方向 stream 数','writer':'INT32 writer',
           'links':'物理链路','endpoint':'端点','c2c_sram':'片间 SRAM 服务','flight':'每跳传播时间',
           'network_reduce':'端点 INT32 归约','matrix':'矩阵 MAC/拍','vector':'向量运算/拍',
           'row_ii':'MXM 行启动速率','first_result':'MXM 首结果延迟倒数',
           'macro_service':'Macro 输入服务速率','steady_only':'Macro 输入服务速率（固定首行延迟）'}
    results=audit['results']
    groups=['llama3_70b/full','llama3_70b/backbone','deepseek_r1/full','deepseek_r1/backbone']
    lines=['# 四种架构的单序列 Decode 对照','',
           f"模拟器源码指纹 `{audit['source']['source_sha256'][:12]}`。每格为含网时延（ms/步）和相对本列基线的时延降幅。"
           '正值表示加快，负值表示变慢。DeepSeek 每条路线先取两步平均，再对 16 条路线等权平均。','',
           'LLaMA 初始 KV 为 4,096，DeepSeek 为 131,072。所有模型运行均启用自动分块。'
           '每种架构沿用原分片、物理映射、时钟和容量。','',
           '自动分块基线图与各表的「基线」行均取自同一份账本。'
           '[整模](model_latency_full_auto_tile.svg) · [Backbone](model_latency_backbone_auto_tile.svg) · '
           '[按层外推与整模回放](model_latency_extrapolated_vs_full_auto_tile.svg)','']
    for arch,title in titles.items():
        lines += [f'## {title}','','| 对照 | LLaMA 整模 | LLaMA 80 层 backbone | DeepSeek 61 层整模 | DeepSeek 4 层 backbone |',
                  '|---|---:|---:|---:|---:|']
        labels=list(results[groups[0]][arch])
        for key in labels:
            name,scale=split_label(key)
            if name=='baseline':
                label='基线'
            else:
                fixed=name.endswith('_fixed_reservation')
                name=name.removesuffix('_fixed_reservation')
                label=' + '.join(terms.get(k,k) for k in name.split('+'))
                label = '基线' if name=='baseline' else f'{label} ×{scale:g}'
                if fixed:
                    label+='（每拍访存预约固定为基线）'
            cells=[]
            for g in groups:
                v=results[g][arch][key]
                cells.append(f"{v['mean_ms']:,.4f}"+(f" / {v['reduction_pct']:+.3f}%" if name!='baseline' else ''))
            lines.append('| '+' | '.join([label,*cells])+' |')
        lines.append('')
    lines+=['原生 TSP 的首结果速率 ×2 对应 20 → 10 拍。CIM 的 Macro 服务速率 ×2 对应 8 → 4 拍。'
            '两项均为时序假设。网络速率和每跳传播时间分别调整。','',
            '逐路线均值、极值和配对降幅范围见 [audit.json](audit.json)。单次回放及容量数据在 '
            '[rows](rows)，独立回放和代表层算子周期换算结果在 [probes](probes)。']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions enabled (remove -O)")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--model',choices=MODELS,nargs='+',default=MODELS)
    parser.add_argument('--scope',choices=SCOPES,nargs='+',default=list(SCOPES))
    parser.add_argument('--arch',choices=bw.ACTIVE,nargs='+',default=list(bw.ACTIVE))
    parser.add_argument('--direct-probes',action='store_true',help='Replay one route with uncached kernels for every control')
    parser.add_argument('--summarize',action='store_true',help='Verify all route pairs and independent probes, then write the combined report')
    parser.add_argument('--plot-audit', type=Path, metavar='AUDIT_JSON',
                        help='Redraw the baseline charts and comparison table from a saved audit')
    args=parser.parse_args()
    if args.plot_audit:
        render_comparison(args.plot_audit.parent, read(args.plot_audit))
        return
    src, old, root = sources()
    root.mkdir(parents=True,exist_ok=True)
    if args.summarize:
        result=summarize(root,old,src)
        print(result['distinct_cases_verified'],'verified,',result['independent_uncached_probes'],'independent probes')
        return
    jobs=work(root,old,args.scope,args.model,args.arch)
    worker=direct_probe if args.direct_probes else job
    if args.direct_probes:
        jobs=[j for j in jobs if j[-1][0]==0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(worker,*j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            j=futures[f]
            f.result()
            print(i,'/',len(jobs),*j[1:4],j[4][0],flush=True)
    assert snapshot(bw.ROOT)['source_sha256']==src['source_sha256']


if __name__ == '__main__':
    main()
