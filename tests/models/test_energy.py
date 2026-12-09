import json
from math import sqrt
from pathlib import Path
import tempfile
import unittest

from src.models.energy import PROFILE_DIR, attach_decode_energy, summarize_decode_energy


def action(component, name, category, count, unit, *, basis="logical", dtype="INT8", **fields):
    return dict(component=component, name=name, category=category, count=count, unit=unit, basis=basis,
                dtype=dtype, role="action", **fields)


def one_profile(arch, actions, chips, *, mode="count"):
    return dict(
        architecture=arch, mode=mode, request={"batch": 2, "decode_steps": len(chips[0]["steps"])},
        profiles={"p": {"nodes": [{"action_counts": actions}]}}, chips=chips,
    )


class DecodeEnergyTest(unittest.TestCase):
    def test_tsp_separates_mxm_psum_registers_and_lw_destination_writes(self):
        actions = {
            "mxm_mac": action("mxm", "mac", "matrix", 320, "MAC", basis="padded", dtype="INT8xINT8->INT32"),
            "mxm_psum_add_ops": action("inter_superlane_reduction", "add", "vector", 19, "op",
                                      basis="padded", dtype="INT32"),
            "lw_register_write_bytes": action("mxm_weight_register", "write", "onchip_memory", 64, "byte",
                                             basis="padded"),
            "weight_install_bytes": action("weight_buffer_to_mxm", "transfer", "onchip_transfer", 0, "byte",
                                          basis="padded"),
        }
        report = one_profile("tsp", actions, [dict(chip_id=0, layers=[0, 1], steps=[{"block": "p"}])])
        energy = summarize_decode_energy(report, None)
        rows = {row["native_action"]: row for row in energy["by_action"]}
        register = 0.042523412408479434
        systolic_mac = 0.09229278476121627 + (88 / 32) * register
        self.assertAlmostEqual(rows["mxm_mac"]["energy_pj"], 320 * systolic_mac)
        self.assertAlmostEqual(rows["mxm_psum_add_ops"]["energy_pj"], 19 * (3 * register))
        self.assertAlmostEqual(rows["lw_register_write_bytes"]["energy_pj"], 64 * register / 4)
        self.assertNotIn("weight_install_bytes", rows)
        self.assertEqual(energy["status"], "available")

    def test_shared_llama_profiles_and_hbm_units(self):
        read = action("hbm", "read", "offchip_memory", 16, "byte", attributes={"native_action": "hbm_read"})
        chips = [
            dict(chip_id=0, layers=[0, 2], steps=[{"block": "p", "embedding": "p", "useful_macs": 0}] * 2),
            dict(chip_id=1, layers=[2, 5], steps=[{"block": "p", "head": "p"}] * 2),
        ]
        report = one_profile("tpu", {"embedding/t0/hbm_read": read}, chips, mode="timing")
        report["critical_path_cycles"] = 100
        energy = summarize_decode_energy(report, 1.25e9)
        row, = energy["by_action"]
        self.assertEqual(row["billed_count"], (3 + 4) * 2 * 16 * 8)
        self.assertEqual(row["target_evidence"], "source_operating_point")
        self.assertEqual(row["coefficient_pj"], 3.59)
        total = row["billed_count"] * 3.59
        self.assertAlmostEqual(energy["modeled_dynamic_energy_pj"], total)
        self.assertAlmostEqual(energy["modeled_dynamic_energy_pj_per_token"], total / 4)
        self.assertAlmostEqual(energy["by_step"][0]["modeled_dynamic_energy_pj"], total / 2)
        self.assertAlmostEqual(energy["by_chip"][0]["modeled_dynamic_energy_pj"], total * 3 / 7)
        self.assertAlmostEqual(energy["average_modeled_dynamic_power"]["elapsed_seconds"], 100 / 1.25e9)
        self.assertIsNone(summarize_decode_energy(report, None)["average_modeled_dynamic_power"])

    def test_deepseek_cim_distinct_array_and_peripheral_charges(self):
        issued = action("macro", "mac", "matrix", 100, "MAC", basis="padded", dtype="INT8xINT8->INT32")
        inner = dict(component="macro", category="cim_internal", basis="modeled_internal")
        actions = {
            "issued_mac": issued,
            "result_bytes": action(name="result_bytes", count=80, unit="byte", **inner),
            "result_buffer_read_bytes": action("cim_result_buffer", "read", "onchip_memory", 4, "byte",
                                               basis="modeled_internal", dtype="INT32"),
            "result_buffer_write_bytes": action("cim_result_buffer", "write", "onchip_memory", 4, "byte",
                                                basis="modeled_internal", dtype="INT32"),
            "program_bytes": action(name="program_bytes", count=12, unit="byte", **inner),
            "launches": action(name="launches", count=2, unit="launch", **inner),
            "activation_capture_bytes": action(name="activation_capture_bytes", count=16, unit="byte", **inner),
            "context_switches": action(name="context_switches", count=3, unit="switch", **inner),
        }
        report = one_profile("tsp_cim", actions, [
            dict(chip_id=0, layers=[0, 4], steps=[{"runs": {"0/mla": "p", "1/mla": "p"}}]),
        ])
        energy = summarize_decode_energy(report, None)
        rows = {row["native_action"]: row for row in energy["by_action"]}
        self.assertEqual({name: row["billed_count"] for name, row in rows.items()},
                         {"issued_mac": 200, "result_buffer_read_bytes": 8, "result_buffer_write_bytes": 8,
                          "program_bytes": 24,
                          "activation_capture_bytes": 32, "context_switches": 6})
        register_read = 32 * 0.042523412408479434 / 4
        switch_energy = 6 * 0.14333 * (0.7 * 16 / 32 + 0.3) * (16 / 64) ** 0.78 * sqrt(12 / 22)
        weight_program = 24 * 0.019491827271473878
        result_read = 0.336343 * sqrt(12 / 22)
        result_write = 0.634648 * sqrt(12 / 22)
        subtotal = 200 * (2 / 30.3) * sqrt(12 / 7) + result_read + result_write + weight_program
        self.assertAlmostEqual(rows["result_buffer_read_bytes"]["energy_pj"], result_read)
        self.assertAlmostEqual(rows["result_buffer_write_bytes"]["energy_pj"], result_write)
        self.assertAlmostEqual(rows["program_bytes"]["energy_pj"], weight_program)
        self.assertAlmostEqual(rows["activation_capture_bytes"]["energy_pj"], register_read)
        self.assertAlmostEqual(rows["context_switches"]["energy_pj"], switch_energy)
        self.assertAlmostEqual(energy["by_category_pj"]["on_chip_storage"], register_read)
        self.assertAlmostEqual(energy["modeled_dynamic_energy_pj"], subtotal + register_read + switch_energy)
        self.assertEqual(energy["status"], "available")
        self.assertEqual(energy["unavailable_actions"], [])
        self.assertIsNone(energy["average_modeled_dynamic_power"])

    def test_active_mac_billing_excludes_m_padding_and_adds_onchip_leakage(self):
        actions = {
            "matrix_mac": action("mxu", "mac", "matrix", 128 * 128 * 128, "MAC", basis="padded", dtype="INT8xINT8->INT32"),
            "active_matrix_mac": action("mxu", "active_mac", "matrix", 1 * 128 * 128, "MAC", basis="padded", dtype="INT8xINT8->INT32"),
        }
        chips = [dict(chip_id=0, layers=[0, 1], steps=[{"block": "p"}])]
        report = one_profile("tpu", actions, chips, mode="timing")
        report["critical_path_cycles"] = 1_000_000  # 1 ms at 1 GHz
        energy = summarize_decode_energy(report, 1e9)
        rows = {row["native_action"]: row for row in energy["by_action"]}
        self.assertNotIn("matrix_mac", rows)
        self.assertEqual(rows["active_matrix_mac"]["billed_count"], 128 * 128)
        leak = energy["onchip_leakage"]
        self.assertEqual(leak["status"], "available")
        self.assertEqual(leak["active_chips"], 1)
        expected_leak_pj = leak["onchip_leakage_w_per_chip"] * 1e-3 * 1e12
        self.assertAlmostEqual(leak["modeled_onchip_leakage_energy_pj"], expected_leak_pj)
        self.assertAlmostEqual(energy["modeled_total_chip_energy_pj"],
                               energy["modeled_dynamic_energy_pj"] + expected_leak_pj)

    def test_operator_breakdown_keeps_parallel_energy_and_shared_invocations(self):
        chips = [
            dict(chip_id=0, layers=[0, 2], steps=[{"block": "p"}] * 2),
            dict(chip_id=1, layers=[2, 5], steps=[{"block": "p"}] * 2),
        ]
        read = action("hbm", "read", "offchip_memory", 16, "byte")
        report = one_profile("tpu", {"read": read}, chips, mode="timing")
        norm, = report["profiles"]["p"]["nodes"]
        norm["operator_group"] = "rmsnorm"
        report["profiles"]["p"]["nodes"].append(
            dict(operator_group="ffn", action_counts={"read": dict(read, count=8),
                                                      "write": action("hbm", "write", "offchip_memory", None, "byte")})
        )
        report.update(critical_path_cycles=100, critical_path=[dict(operator_group="rmsnorm", cycles=100)])
        attach_decode_energy(report, 1e9)
        norm, ffn = (report["by_operator"][group] for group in ("rmsnorm", "ffn"))
        self.assertEqual((norm["critical_path_cycles"], ffn["critical_path_cycles"]), (100, 0))
        self.assertEqual((norm["latency_fraction"], ffn["latency_fraction"]), (1, 0))
        self.assertAlmostEqual(norm["modeled_dynamic_energy_pj"], 10 * 16 * 8 * 3.59)
        self.assertAlmostEqual(ffn["modeled_dynamic_energy_pj"], 10 * 8 * 8 * 3.59)
        self.assertEqual((norm["energy_status"], ffn["energy_status"]), ("available", "partial"))
        self.assertEqual(report["energy"]["status"], "partial")

    def test_unavailable_count_and_missing_positive_coefficient(self):
        actions = {
            "read": action("hbm", "read", "offchip_memory", 2, "byte"),
            "write": action("hbm", "write", "offchip_memory", None, "byte"),
            "zero": action("hbm", "write", "offchip_memory", 0, "byte"),
        }
        report = one_profile("tpu", actions, [dict(chip_id=0, layers=[0, 2], steps=[{"block": "p"}])])
        profile = json.loads((PROFILE_DIR / "tpu.json").read_bytes())
        profile["coefficients"] = [r for r in profile["coefficients"] if r["component"] != "hbm"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            energy = summarize_decode_energy(report, None, profile_path=path)
        missing = {row["native_action"]: row for row in energy["unavailable_actions"]}
        self.assertEqual(energy["status"], "partial")
        self.assertEqual(energy["by_chip"][0]["status"], "partial")
        self.assertEqual(set(missing), {"read", "write"})
        self.assertEqual(missing["read"]["source_count"], 4)
        self.assertIsNone(missing["write"]["source_count"])
        self.assertEqual(missing["write"]["unavailable_count_occurrences"], 2)

    def test_frozen_coefficients_link_to_their_values_and_sources(self):
        conversions = json.loads((PROFILE_DIR / "target-conversions.json").read_bytes())["rows"]
        sources = json.loads((PROFILE_DIR / "source-estimates.json").read_bytes())
        for arch in ("ascend", "tpu", "tsp", "tsp_cim"):
            profile = json.loads((PROFILE_DIR / f"{arch}.json").read_bytes())
            for row in profile["coefficients"]:
                file, _, index = row["derivation_ref"].partition("#/rows/")
                self.assertEqual(file, "target-conversions.json")
                conversion = conversions[int(index)]
                self.assertEqual(conversion["architecture"], arch)
                self.assertEqual(conversion["target_value"], row["value"])
                for key in ("component", "action", "attributes", "unit"):
                    self.assertEqual(conversion[key], row[key])
                file, _, pointer = conversion["source_ref"].partition("#/")
                self.assertEqual(file, "source-estimates.json")
                source = sources
                for field in pointer.split("/"):
                    source = source[field]
                self.assertIsNotNone(source)
