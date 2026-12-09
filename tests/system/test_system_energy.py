from unittest import TestCase
from unittest.mock import patch

from src.system.energy import LinkTraffic, summarize_system_energy
from src.system.topology import Fabric, load_config


def record_transfer(traffic, fabric, src, dst, size, *, frames=None):
    for link in fabric.route(src, dst):
        row = dict(action="hop", medium=fabric.links[link // 2][2], link=link, bytes=size,
                   src_rank=src, dst_rank=dst)
        if frames is not None:
            row["frame_bytes"] = frames
        traffic.record(row)


class SystemEnergyTests(TestCase):
    def test_cim_transit_padded_frames_and_partial_chip(self):
        fabric = Fabric(load_config("tsp_cim"), 65)
        src, dst = fabric.order[0], fabric.order[64]
        traffic = LinkTraffic(fabric, {src: src, dst: dst})
        size = 324  # A full vector and a padded tail.
        frame_bytes = 656
        record_transfer(traffic, fabric, src, dst, size, frames=frame_bytes)
        route = fabric.route(src, dst)
        transit_bytes = size * (len(route) - 1)
        report = dict(architecture="tsp_cim", request=dict(batch=2, decode_steps=3),
                      energy=dict(modeled_dynamic_energy_pj=100., status="partial", unavailable_actions=[{}]))
        energy = summarize_system_energy(report, dict(endpoint_read_bytes=size, endpoint_write_bytes=size,
                                         transit_sram_read_bytes=transit_bytes, transit_sram_write_bytes=transit_bytes,
                                         int32_adds=81, reduction_read_bytes=648, reduction_write_bytes=324),
                                         traffic, "MEM", None)
        comm = energy["communication"]
        subtotal = 100.
        self.assertIn("rack", comm["links"]["by_medium"])
        for medium, row in comm["links"]["by_medium"].items():
            hops = sum(fabric.links[link // 2][2] == medium for link in route)
            self.assertEqual(row["billed_bits"], hops * frame_bytes * 8)
            subtotal += hops * frame_bytes * 8 * (35 if medium == "rack" else 3.2)
        for group, reads, writes in (("endpoint", size, size), ("forwarding", transit_bytes, transit_bytes),
                                      ("reduction", 648, 324)):
            expected = reads * 0.4138588264281674 + writes * 0.350876757103136
            if group == "reduction":
                expected += 81 * 0.1402239054317115
                self.assertEqual(comm[group]["by_action"]["int32_adds"]["coefficient"]["component"], "vxm")
            self.assertAlmostEqual(comm[group]["modeled_energy_joules"] * 1e12, expected)
            subtotal += expected
        self.assertAlmostEqual(energy["modeled_energy_joules"] * 1e12, subtotal)
        self.assertAlmostEqual(energy["modeled_energy_joules_per_token"] * 1e12, subtotal / 6)
        self.assertEqual(comm["status"], "available")
        self.assertEqual(energy["status"], "partial")
        self.assertIsNone(energy["average_modeled_power_w"])

    def test_link_scope_and_missing_coefficient(self):
        for arch, transfers, medium in (("ascend", [(0, 8), (0, 64)], "roce"),
                                        ("tpu", [(0, 1), (3, 4), (0, 7)], "ici")):
            with self.subTest(arch=arch):
                fabric = Fabric(load_config(arch), 65)
                traffic = LinkTraffic(fabric, dict(enumerate(range(fabric.slots))))
                for src, dst in transfers:
                    record_transfer(traffic, fabric, src, dst, 4)
                report = dict(architecture=arch, request=dict(batch=1, decode_steps=1))
                args = (report, {}, traffic, "HBM", 10)
                energy = summarize_system_energy(*args)
                row = energy["communication"]["links"]["by_medium"][medium]
                self.assertEqual(row["billed_bits"], 4 * 8 * len(fabric.route(*transfers[0])))
                self.assertEqual(sum(gap["payload_byte_hops"] for gap in row["unavailable_traffic"]),
                                 4 * sum(len(fabric.route(*pair)) for pair in transfers[1:]))
                self.assertEqual(row["status"], "partial")
                self.assertIsNone(energy["chip"]["modeled_energy_joules"])
                with patch("src.system.energy.load_link_coefficients", return_value={}):
                    missing = summarize_system_energy(*args)["communication"]["links"]["by_medium"][medium]
                self.assertEqual(missing["billed_bits"], 0)
                self.assertEqual(missing["status"], "partial")
                self.assertIn("Missing link energy coefficient", [gap["reason"] for gap in missing["unavailable_traffic"]])

    def test_system_static_power_layers_and_energy_efficiency(self):
        fabric = Fabric(load_config("tsp"), 4)
        traffic = LinkTraffic(fabric, {0: 0, 1: 1})
        report = dict(
            architecture="tsp",
            request=dict(batch=1, decode_steps=2),
            chips=[dict(chip_id=0), dict(chip_id=1)],
            step_totals=[dict(logical_useful_macs=50_000_000_000), dict(logical_useful_macs=50_000_000_000)],
            energy=dict(modeled_dynamic_energy_pj=40_000_000_000.0, status="available", unavailable_actions=[]),
        )
        # 2 chips, 10 ms total elapsed (10_000_000 ns)
        energy = summarize_system_energy(report, {}, traffic, "MEM", 10_000_000, active_chips=2)
        st = energy["static"]
        self.assertEqual(st["status"], "available")
        self.assertEqual(st["active_chips"], 2)
        self.assertAlmostEqual(st["onchip_leakage_joules"], 2 * st["onchip_leakage_w_per_chip"] * 0.01)
        self.assertAlmostEqual(st["system_background_joules"], 2 * st["system_background_w_per_chip"] * 0.01)
        self.assertAlmostEqual(st["total_static_joules"], 2 * 55.0 * 0.01)
        self.assertAlmostEqual(energy["dynamic_energy_joules"], 0.04)
        self.assertAlmostEqual(energy["dynamic_plus_leakage_joules"], 0.04 + st["onchip_leakage_joules"])
        self.assertAlmostEqual(energy["modeled_energy_joules"], 0.04 + st["total_static_joules"])
        # Logical ops = 2 * 100e9 = 200e9 -> 0.2 TOP -> dyn EE = 0.2 / 0.04 = 5.0 TOPS/W
        self.assertAlmostEqual(energy["energy_efficiency"]["dynamic_tops_per_w"], 5.0)
        self.assertAlmostEqual(energy["energy_efficiency"]["total_tops_per_w"], 0.2 / energy["modeled_energy_joules"])
