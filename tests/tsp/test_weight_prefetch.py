"""Hand schedules and conservation checks for the finite LW buffer."""
import copy
import unittest

from src.core.tsp.pipeline import schedule_prefetch
from src.core.tsp.simulator import TSPSimulator
from src.hardware.tsp import TSPSpec
from src.utils.tsp_config import TSPConfigLoader


CAPS = dict(mem_read=10, mem_write=10, stream_to_mxm=10, stream_to_vxm=10)


def tile(duration=20, weight=100, read=5, stream=5, write=5):
    rates = dict(mem_read=read, mem_write=write, stream_to_mxm=stream, stream_to_vxm=5)
    return dict(mxm_issue_interval=1, row_transfers=[(0, duration, {k: v*duration for k,v in rates.items()})],
                rows=1, first_row_cycles=duration, row_interval_cycles=1,
                offset_mkn=[0, 0, 0], first_write_offset=duration, write_service_cycles=1,
                acc_offset=0, psum_read_offset=None,
                weight_bytes=weight, weight_stream_bytes=weight,
                row_payload_bytes=dict(mem_read=read, mem_write=write,
                                       stream_to_mxm=stream, stream_to_vxm=5))


class WeightPrefetchTest(unittest.TestCase):
    def test_hand_schedule_cold_fill_overlap_and_iw_release(self):
        r = schedule_prefetch([tile(), tile(), tile()], CAPS, 1, 100)
        # Cold LW 10; each IW 1 + rows 20. Each next LW takes 20 residual cycles.
        self.assertEqual(r['total_cycles'], 73)
        self.assertEqual(r['elapsed_stages'], dict(weight_load_stall=10, install=3, row_service=60,
                                                  output_interlock=0, writeback_drain=0))
        self.assertEqual(r['weight_load_cycles'], 50)
        self.assertEqual(r['weight_load_overlap_cycles'], 40)
        t = r['schedule']['tiles']
        self.assertEqual([(x['install_start'], x['pipeline_start'], x['pipeline_end']) for x in t],
                         [(10, 11, 31), (31, 32, 52), (52, 53, 73)])
        self.assertEqual(t[1]['weight_load'], dict(start=11, end=31))
        self.assertEqual(t[2]['weight_load'], dict(start=32, end=52))

    def test_reads_and_input_stream_contend_writes_are_independent(self):
        for option, expected in ((dict(read=10), 62), (dict(stream=10), 62), (dict(write=10), 52)):
            r = schedule_prefetch([tile(**option), tile()], CAPS, 1, 100)
            self.assertEqual(r['total_cycles'], expected)
            for resource in r['resources'].values():
                self.assertLessEqual(resource['peak_reserved_bpc'], resource['capacity_bpc'])

    def test_partial_prefetch_and_exact_fractional_tail(self):
        r = schedule_prefetch([tile(duration=5), tile(duration=5)], CAPS, 1, 100)
        # Next LW: 25 bytes during rows, then 75 bytes / 10 B/c rounded to 8.
        self.assertEqual(r['total_cycles'], 30)
        self.assertEqual(r['weight_load_stall_cycles'], 18)
        self.assertEqual(r['weight_load_overlap_cycles'], 5)
        self.assertEqual([s['payload_bytes'] for s in r['schedule']['weight_load_segments']], [100, 25, 75])
        self.assertEqual(sum(r['elapsed_stages'].values()), r['total_cycles'])

    def test_one_pending_buffer_spans_reused_m_tiles(self):
        r = schedule_prefetch([tile(duration=5), tile(duration=15, weight=0), tile()], CAPS, 1, 100)
        self.assertEqual(r['total_cycles'], 52)
        self.assertEqual(r['schedule']['tiles'][2]['weight_load'], dict(start=11, end=31))
        self.assertNotIn('weight_load', r['schedule']['tiles'][1])
        with self.assertRaisesRegex(ValueError, 'weight_buffer_bytes'):
            schedule_prefetch([tile()], CAPS, 1, 99)

    def test_vector_padding_and_lw_do_not_depend_on_switch_propagation(self):
        a = tile(weight=16); a['weight_stream_bytes'] = 20
        r = schedule_prefetch([a], CAPS, 1, 16)
        self.assertEqual(r['weight_load_cycles'], 2)
        self.assertEqual(r['install_cycles'], 1)
        self.assertEqual(r['schedule']['weight_load_segments'][0]['payload_bytes'], 16)
        slow = schedule_prefetch([a], CAPS, 2, 16)
        self.assertEqual(slow['weight_load_cycles'], 2)
        self.assertEqual(slow['install_cycles'], 1)
        self.assertEqual(slow['schedule']['tiles'][0]['install_tail_cycle'], 2 + 2)

    def test_pending_writes_overlap_independent_blocks_but_interlock_dependent_rows(self):
        first = dict(tile(3), rows=3, row_interval_cycles=3, first_write_offset=20)
        independent = dict(tile(3, weight=10), offset_mkn=[0, 0, 16], first_write_offset=20)
        dependent = dict(tile(3, weight=10), offset_mkn=[0, 16, 0], rows=3, psum_read_offset=0,
                         first_write_offset=20)
        r = schedule_prefetch([first, independent, dependent], CAPS, 19, 100)
        a, b, c = r['schedule']['tiles']
        self.assertLess(b['first_acc_cycle'], a['pipeline_end'])
        self.assertGreater(c['output_interlock_cycles'], 0)
        for row in range(3):
            self.assertGreaterEqual(c['first_psum_read_cycle'] + row * c['row_interval_cycles'],
                                    a['first_row_write_cycle'] + row * a['row_interval_cycles'])
        self.assertEqual(r['total_cycles'], c['pipeline_end'])

    def test_direct_path_and_cross_k_follow_selected_mem_quads(self):
        sim = TSPSimulator(TSPSpec(TSPConfigLoader().load_hardware_config()))
        for allocation, direct, back in (([0], 8, 12), ([40], 18, 2), ([0, 43], 18, 12)):
            r = sim.simulate(1, 32, 16, tile=(1, 16, 16), mode='timing', mem_slices=allocation)
            route = r['timing']['derived_services']['west_writeback_route_cycles']
            self.assertEqual((route['direct_to_mem'], route['vxm_to_mem']), (direct, back))
            a, b = r['schedule']['tiles']
            self.assertEqual(a['first_row_write_cycle'] - a['first_acc_cycle'], 20 + 1 + direct + 1)
            self.assertEqual(b['first_row_write_cycle'] - b['first_acc_cycle'],
                             20 + 1 + 21 + 1 + 4 + back + 1)
            self.assertLessEqual(a['pipeline_end'], b['first_psum_read_cycle'])

    def test_loop_order_can_expose_real_cross_k_wait(self):
        sim = TSPSimulator(TSPSpec(TSPConfigLoader().load_hardware_config()))
        independent = sim.simulate(1, 8192, 641, loop_order="KNM", mode="timing")
        consecutive_k = sim.simulate(1, 8192, 641, loop_order="NKM", mode="timing")
        self.assertEqual(independent["counts"], consecutive_k["counts"])
        self.assertEqual(independent["timing"]["elapsed_cycles"]["by_stage"]["output_interlock"], 0)
        self.assertEqual(consecutive_k["timing"]["elapsed_cycles"]["by_stage"]["output_interlock"], 288)

    def test_existing_schema_nine_config_uses_its_own_services_with_rolling_iw(self):
        cfg = TSPConfigLoader().load_hardware_config()
        cfg['execution']['rules']['inter_tile_overlap'] = 'weight_prefetch'
        cfg['parameters']['mem_read_bpc']['value'] = 160
        spec = TSPSpec(cfg)
        self.assertEqual(spec.execution['rules']['inter_tile_overlap'], 'weight_prefetch_and_writeback')
        r = TSPSimulator(spec).simulate(1, 320, 640, mode='timing')
        self.assertEqual(r['timing']['weight_load_stall_cycles'], 30)
        self.assertEqual(cfg['execution']['rules']['inter_tile_overlap'], 'weight_prefetch')

    def test_native_resource_dependencies_and_byte_conservation(self):
        sim = TSPSimulator(TSPSpec(TSPConfigLoader().load_hardware_config()))
        for order in ('KNM', 'MKN', 'KMN', 'NKM'):
            for slices, streams in (([0], 1), ([0], 32), (None, 32)):
                r = sim.simulate(7, 321, 641, mode='timing', loop_order=order,
                                 tile=(3, 320, 640), mem_slices=slices, streams=streams)
                timing, schedule = r['timing'], r['schedule']
                self.assertEqual(sum(timing['elapsed_cycles']['by_stage'].values()), timing['total_cycles'])
                self.assertEqual(timing['weight_load_cycles'],
                                 timing['weight_load_stall_cycles'] - timing['weight_load_port_wait_cycles']
                                 + timing['weight_load_overlap_cycles'])
                self.assertAlmostEqual(sum(s['payload_bytes'] for s in schedule['weight_load_segments']),
                                       r['counts']['mem_read_weight_bytes'])
                self.assertAlmostEqual(sum(s['stream_bytes'] for s in schedule['weight_load_segments']),
                                       r['counts']['weight_stream_bytes'])
                previous_end = buffer_free = previous_write = 0
                writes = {}
                for t in schedule['tiles']:
                    self.assertGreaterEqual(t['install_start'], previous_end)
                    if t['weight_bytes']:
                        self.assertGreaterEqual(t['weight_load']['start'], buffer_free)
                        self.assertLessEqual(t['weight_load']['end'], t['install_start'])
                        buffer_free = t['install_end']
                    previous_end = t['issue_window_end']
                    self.assertGreaterEqual(t['first_row_write_cycle'] - t['write_service_cycles'], previous_write)
                    previous_write = t['pipeline_end']
                    ms, ks, ns = t['offset_mkn']
                    for row in range(t['rows']):
                        offset = row * t['row_interval_cycles']
                        if ks:
                            self.assertGreaterEqual(t['first_psum_read_cycle'] + offset, writes[ms + row, ns])
                        writes[ms + row, ns] = t['first_row_write_cycle'] + offset
                self.assertEqual(timing['total_cycles'], max(writes.values()))
                for resource in timing['resources'].values():
                    self.assertLessEqual(resource['peak_reserved_bpc'], resource['capacity_bpc'])
                self.assertEqual(r['counts'], sim.simulate(7, 321, 641, loop_order=order,
                    tile=(3, 320, 640), mem_slices=slices, streams=streams)['counts'])

    def test_outstanding_row_traffic_shares_ports_with_next_weight(self):
        from collections import Counter, defaultdict
        from fractions import Fraction
        sim = TSPSimulator(TSPSpec(TSPConfigLoader().load_hardware_config()))
        report = sim.simulate(1, 1280, 641, mode="timing", mem_slices=[0], streams=32)
        schedule = report["schedule"]
        caps = {k: v["capacity_bpc"] for k, v in report["timing"]["resources"].items()}
        by_cycle = defaultdict(Counter)
        for tile in schedule["tiles"]:
            for offset, duration, amount in tile["row_transfers"]:
                start = tile["pipeline_start"] + offset
                for at in range(start, start + duration):
                    by_cycle[at].update({k: Fraction(n, duration) for k, n in amount.items()})
        counts = report["counts"]
        self.assertEqual(sum(row["mem_read"] for row in by_cycle.values()),
                         counts["mem_read_activation_bytes"] + counts["mem_read_psum_bytes"])
        for load in schedule["weight_load_segments"]:
            for at in range(load["start"], load["end"]):
                by_cycle[at].update(load["rates_bpc"])
        for row in by_cycle.values():
            for k, rate in row.items():
                self.assertLessEqual(rate, caps[k] + 1e-9)
        self.assertAlmostEqual(sum(row["mem_read"] for row in by_cycle.values()),
                               counts["mem_read_weight_bytes"] + counts["mem_read_activation_bytes"]
                               + counts["mem_read_psum_bytes"])

    def test_acc_interval_survives_m_tile_boundary(self):
        cfg = TSPConfigLoader().load_hardware_config()
        cfg["parameters"]["mxm_row_ii"]["value"] = 32
        sim = TSPSimulator(TSPSpec(cfg))
        for tm in (1, 2):
            result = sim.simulate(2, 320, 640, mode="timing", tile=(tm, 320, 640))
            issues = [t["first_acc_cycle"] + row * t["row_interval_cycles"]
                      for t in result["schedule"]["tiles"] for row in range(t["rows"])]
            self.assertEqual(result["counts"]["weight_install_count"], 1)
            self.assertGreaterEqual(issues[1] - issues[0], 32)

    def test_capacity_is_finite_and_old_serial_policy_is_rejected(self):
        cfg = TSPConfigLoader().load_hardware_config()
        self.assertTrue(all(p['value'] is not None for p in cfg['parameters'].values()))
        for key, value in (('weight_load_overlap', 'serialized'), ('rules',
                dict(inter_tile_overlap='none', mem_read_write='independent_assumed_conflict_free'))):
            bad = copy.deepcopy(cfg); bad['execution'][key] = value
            with self.assertRaises(ValueError): TSPSpec(bad)
        cfg['parameters']['weight_buffer_bytes']['value'] = 256
        sim = TSPSimulator(TSPSpec(cfg))
        for mode in ('count', 'timing'):
            with self.assertRaisesRegex(ValueError, 'weight_buffer_bytes'):
                sim.simulate(1, 32, 16, mode=mode)
            self.assertEqual(sim.simulate(1, 32, 16, mode=mode, tile=(1, 16, 16))['counts']['weight_install_count'], 2)
