import json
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
            "result_bytes": action(name="result_bytes", count=4, unit="byte", **inner),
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
                         {"issued_mac": 200, "result_bytes": 8, "program_bytes": 24,
                          "activation_capture_bytes": 32, "context_switches": 6})
        register_read = 32 * 0.042523412408479434 / 4
        sram_reads = 6 * 16 * 0.4138588264281674
        subtotal = 200 * (2 / 30.3) + 8 * 0.4138588264 + 24 * 0.3508767571
        self.assertAlmostEqual(rows["activation_capture_bytes"]["energy_pj"], register_read)
        self.assertAlmostEqual(rows["context_switches"]["energy_pj"], sram_reads)
        self.assertAlmostEqual(energy["by_category_pj"]["on_chip_storage"], register_read)
        self.assertAlmostEqual(energy["modeled_dynamic_energy_pj"], subtotal + register_read + sram_reads)
        self.assertEqual(energy["status"], "available")
        self.assertEqual(energy["unavailable_actions"], [])
        self.assertIsNone(energy["average_modeled_dynamic_power"])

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
