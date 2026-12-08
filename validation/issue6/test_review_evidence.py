"""Negative controls for the review evidence. Run with unittest discover in this directory."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import decode_provenance as provenance
import generate_tpu_ffn as ffn
import verify_decode_coverage as coverage
import verify_tpu_k128 as k128


class FFNEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ffn.generate()

    def verify(self, full):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'ffn-feed.json'
            path.write_text(json.dumps(full), encoding='utf8')
            return k128.audit(path)

    def test_all_five_variants_match_independent_traces(self):
        self.assertEqual(len(self.verify(self.report)['full_replay_ms_per_step']), 5)

    def test_missing_cases_and_shifted_time_fail(self):
        for change in ('empty', 'missing_variant', 'missing_node', 'wrong_tile', 'shifted_latency'):
            with self.subTest(change=change):
                full = deepcopy(self.report)
                cases = full['variants']
                if change == 'empty':
                    cases.clear()
                elif change == 'missing_variant':
                    del cases['K128_gate_up']
                elif change == 'missing_node':
                    del cases['K128_fill_last']['nodes']['ffn.up']
                elif change == 'wrong_tile':
                    cases['frozen']['nodes']['ffn.gate']['tile'][1] //= 2
                else:
                    for row in [full['baseline'], *cases.values()]:
                        row['mean_ms'] += 1
                        row['steps_ms'] = [x+1 for x in row['steps_ms']]
                with self.assertRaises(ValueError):
                    self.verify(full)


class CheckpointTests(unittest.TestCase):
    def test_old_inputs_swapped_probes_and_corruption_fail(self):
        ref = dict(provenance=dict(source_sha256='source'), case_sha256='case', run_id='run',
                   request=dict(batch=1), samples=[dict(seed=0,scenario='spread')])
        identity = coverage.inputs(ref,'row','deepseek_r1','full','tsp','baseline',0)
        row = dict(steps_ms=[1.5,2.5])
        with TemporaryDirectory() as temp:
            path = Path(temp)/'baseline-00.json'
            provenance.atomic_write(path, row)
            self.assertIsNone(provenance.cached_row(path, identity))
            provenance.atomic_write(path, provenance.seal(row, identity))
            self.assertEqual(provenance.require_row(path, identity), row)
            for key in ('source','case_sha256','run_id','generators','scope','route','seed','arch','label','kind'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    provenance.require_row(path, {**identity, key:'different'})
            content = json.loads(path.read_bytes())
            content['row']['steps_ms'].reverse()
            provenance.atomic_write(path, content)
            self.assertIsNone(provenance.cached_row(path, identity))
            path.write_bytes(b'{')
            self.assertIsNone(provenance.cached_row(path, identity))

    def test_reference_requires_accepted_case_hash_and_current_sources(self):
        with TemporaryDirectory() as temp, patch.object(coverage,'ROOT',Path(temp)), patch.object(
                coverage,'current_source',return_value='current'):
            self.addCleanup(coverage.reference.cache_clear)
            self.addCleanup(coverage.reference_run.cache_clear)
            coverage.reference.cache_clear()
            coverage.reference_run.cache_clear()
            run = Path(temp)/'full/20260101'
            path = run/'tpu/llama3_70b/system.json'
            path.parent.mkdir(parents=True)
            path.write_text('{}',encoding='utf8')
            cases = {f'{a}/{m}':dict(status='passed', source_sha256='stale', system_sha256='changed')
                     for a in coverage.bw.ACTIVE for m in coverage.MODELS}
            audit = dict(passed=True, scope='full', run_id=run.name, cases=cases)
            provenance.atomic_write(run/'acceptance.json',audit)
            with self.assertRaises(FileNotFoundError):
                coverage.reference_run('full')
            for case in cases.values():
                case['source_sha256'] = 'current'
            provenance.atomic_write(run/'acceptance.json',audit)
            summary = run/'summary.csv'
            header = 'architecture,model,scope,auto_tile\n'
            lines = [f"{a},{m},full,False\n" for a in coverage.bw.ACTIVE for m in coverage.MODELS]
            summary.write_text(header + ''.join(lines), encoding='utf8')
            with self.assertRaises(FileNotFoundError):
                coverage.reference_run('full')
            summary.write_text(header + ''.join(lines).replace('False','True'), encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Changed accepted case'):
                coverage.reference('full','tpu','llama3_70b')
