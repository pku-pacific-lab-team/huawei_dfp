from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_models import main as run_models
from scripts.verify_issue6 import audit, audit_minimum, audit_timing
from src.models.chip import load_hardware
from src.models.config import DecodeRequest, load_model
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_cli import write_model_reports
from src.system.deepseek_minimum import resident_lower_bound
from src.system.placement import compact_full_stages, high_compute_stages
from src.system.report import check_pair, sha, snapshot
from src.system.placement import place
from src.system.replay import Replay
from src.system.topology import load_config


class SnapshotTests(unittest.TestCase):
    def test_source_newlines_and_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as temp, patch("src.system.report.subprocess.check_output", return_value=""):
            root = Path(temp)
            source = root / "src" / "model.py"
            config = root / "configs" / "hardware.json"
            ledger = root / "actions.jsonl"
            source.parent.mkdir()
            config.parent.mkdir()
            source.write_bytes(b"value = 1\n")
            config.write_bytes(b'{"chips": 1}\n')
            ledger.write_bytes(b'{"rank": 0}\n')
            fingerprint = snapshot(root)["source_sha256"]
            ledger_hash = sha(ledger)
            for path in (source, config, ledger):
                path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(snapshot(root)["source_sha256"], fingerprint)
            self.assertNotEqual(sha(ledger), ledger_hash)
            config.write_bytes(b'{"chips": 2}\r\n')
            self.assertNotEqual(snapshot(root)["source_sha256"], fingerprint)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.input = cls.root / "inputs" / "ascend_llama3_70b_timing.json"
        pair = cls.input.with_suffix(".communication.json")
        model = run_llama_model(DecodeRequest(1, 4096, 2), "ascend", load_hardware("ascend"))
        write_model_reports(model, cls.input, pair)
        cls.compute = json.loads(cls.input.read_bytes())
        cls.network = json.loads(pair.read_bytes())
        cls.options = ["--system", "--arch", "ascend", "--model", "llama3_70b",
                       "--output-dir", str(cls.root / "results")]
        folder = run_models([*cls.options, "--input-dir", str(cls.input.parent)])
        case_dir = folder / "ascend" / "llama3_70b"
        cls.actions = case_dir / "actions.jsonl"
        cls.case = json.loads((case_dir / "system.json").read_bytes())

    def test_system_energy_reconciles_with_chip_and_hop_ledger(self):
        energy = self.case["energy"]
        comm = energy["communication"]
        hop_bytes = Counter()
        with self.actions.open(encoding="utf-8") as stream:
            for line in stream:
                action = json.loads(line)
                if action.get("action") == "hop":
                    hop_bytes[action["medium"]] += action["bytes"]
        link_pj = sum(hop_bytes[key] * 8 * value for key, value in {"hccs": 3.2, "pcie": 5.6, "roce": 6.0}.items())
        counts = self.case["action_counts"]
        hbm_bytes = sum(counts[key] for key in ("endpoint_read_bytes", "endpoint_write_bytes",
                                                 "reduction_read_bytes", "reduction_write_bytes"))
        comm_pj = link_pj + hbm_bytes * 8 * 3.59 + counts["int32_adds"] * 0.1402239054317115
        total_pj = self.compute["energy"]["modeled_dynamic_energy_pj"] + comm_pj
        self.assertNotIn("static", energy)
        self.assertAlmostEqual(comm["modeled_energy_joules"] / (comm_pj * 1e-12), 1.)
        self.assertAlmostEqual(energy["modeled_energy_joules"] / (total_pj * 1e-12), 1.)
        self.assertEqual(energy["status"], "available")
        self.assertEqual(counts["energy_joules"], comm["modeled_energy_joules"])
        self.assertEqual(self.case["summary"]["modeled_energy_joules"], energy["modeled_energy_joules"])
        self.assertAlmostEqual(energy["average_modeled_power_w"], total_pj * 1e-3 /
                               self.case["compute_and_network"]["system_ns"])

    def test_exposed_critical_path_parts_reconcile_with_wall_time(self):
        fabric, mapping, _ = place(self.compute, load_config("ascend"))
        replay = Replay(self.compute, self.network["events"], fabric, mapping)
        run = replay.run(lambda _: None, breakdown=True)
        parts = run["critical_path_ns"]
        self.assertEqual(run["system_ns"], self.case["compute_and_network"]["system_ns"])
        self.assertAlmostEqual(sum(parts.values()) / run["system_ns"], 1.)
        self.assertTrue(all(ns >= 0 for ns in parts.values()))
        self.assertNotIn("pipeline", parts)
        self.assertEqual({k.removeprefix("control/") for k in parts if k.startswith("control/")},
                         {k.removeprefix("compute/") for k in parts if k.startswith("compute/")})
        for category in ("compute/", "memory/", "network/pp_"):
            self.assertGreater(sum(ns for k, ns in parts.items() if k.startswith(category)), 0)

    def test_external_pp_payload_must_match_hidden_state(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp) / self.input.name
            pair.write_bytes(self.input.read_bytes())
            network = deepcopy(self.network)
            event = next(e for e in network["events"] if e["kind"] == "pp_activation")
            event.update(shape=[1, 1], logical_tensor_bytes=1)
            pair.with_suffix(".communication.json").write_text(json.dumps(network), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pp.*shape disagrees"):
                run_models([*self.options, "--input-dir", temp])

    def test_deepseek_dispatch_uses_selected_expert_shards(self):
        compute = run_deepseek_model(DecodeRequest(1, 32, 1), "ascend", load_hardware("ascend"),
                                     pp=4, tp=1, ep=2, etp=2, backbone=True)
        events = compute.pop("communication_events")
        keys = ("schema_version", "architecture", "model", "source", "request", "mode",
                "model_scope", "configuration", "stages")
        network = {key: compute[key] for key in keys}
        network["events"] = events
        args = (compute, network, "ascend", "deepseek_r1", "backbone")
        self.assertEqual(check_pair(*args), events)
        event = next(e for e in events if e["kind"] == "ep_dispatch")
        event["deliveries"][0]["destination"] = event["deliveries"][0]["source"]
        with self.assertRaisesRegex(ValueError, "dispatch.*deliveries disagrees"):
            check_pair(*args)

    def test_step_boundaries_and_summary_must_match_dag(self):
        def check(case):
            audit_timing(self.compute, self.network["events"], case, self.actions)

        check(self.case)
        case = deepcopy(self.case)
        run = case["compute_and_network"]
        run["system_ns"] = 2.
        for i, step in enumerate(run["steps"]):
            step.update(system_ns=1., end_ns=i+1.)
        with self.assertRaisesRegex(ValueError, "steps differs from DAG replay"):
            check(case)
        case = deepcopy(self.case)
        steps = case["compute_and_network"]["steps"]
        steps[0]["system_ns"] -= 1.
        steps[0]["end_ns"] -= 1.
        steps[1]["system_ns"] += 1.
        with self.assertRaisesRegex(ValueError, "steps differs from DAG replay"):
            check(case)
        case = deepcopy(self.case)
        case["summary"]["system_us_per_step"] *= 0.5
        with self.assertRaisesRegex(ValueError, "summary system_us_per_step"):
            check(case)

    def test_action_timestamps_must_match_dag(self):
        lines = self.actions.read_text(encoding="utf-8").splitlines()
        first = json.loads(lines[0])
        first["finish_ns"] += 1
        lines[0] = json.dumps(first)
        path = self.root / "changed.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "action differs from DAG replay"):
            audit_timing(self.compute, self.network["events"], self.case, path)

    def test_hbm_rank_peaks_must_match_replay(self):
        def check(case):
            audit_timing(self.compute, self.network["events"], case, self.actions)

        case = deepcopy(self.case)
        case["capacity"]["rank_peaks"].reverse()
        check(case)
        for field, value in (
            ("peak_bytes", case["capacity"]["chip_capacity_bytes"] + 1),
            ("peak_bytes", case["capacity"]["rank_peaks"][0]["peak_bytes"] - 1),
            ("communication_scratch_bytes", -1),
        ):
            with self.subTest(field=field, value=value):
                changed = deepcopy(case)
                changed["capacity"]["rank_peaks"][0][field] = value
                with self.assertRaisesRegex(ValueError, "HBM.*rank"):
                    check(changed)
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                changed = deepcopy(case)
                rows = changed["capacity"]["rank_peaks"]
                rows.pop()
                if duplicate:
                    rows.append(rows[0])
                with self.assertRaisesRegex(ValueError, "HBM.*rank"):
                    check(changed)

    def test_hbm_limits_and_summary_must_match_replay(self):
        for section, field, delta in (("capacity", "chip_capacity_bytes", 1), ("capacity", "tightest_rank", 1),
                                      ("capacity", "peak_utilization", -0.01), ("summary", "peak_memory_utilization", -0.01)):
            with self.subTest(field=field):
                changed = deepcopy(self.case)
                changed[section][field] += delta
                with self.assertRaisesRegex(ValueError, field):
                    audit_timing(self.compute, self.network["events"], changed, self.actions)

    def test_tsp_half_chip_peaks_must_match_replay(self):
        for arch in ("tsp", "cim_tsp"):
            with self.subTest(arch=arch):
                folder = run_models(["--system", "--backbone", "--arch", arch, "--model", "llama3_70b",
                                     "--output-dir", str(self.root / "results")])
                path = folder / arch / "llama3_70b" / "system.json"
                case = json.loads(path.read_bytes())
                self.assertEqual(audit(folder, arch, "llama3_70b", "backbone")["status"], "passed")
                cap = case["capacity"]
                row = next(row for row in cap["rank_peaks"] if row["rank"] == cap["tightest_rank"])
                peaks = row["unit_peak_bytes"]
                self.assertGreater(max(peaks), 0)
                original = peaks.copy()
                peaks[peaks.index(max(peaks))] = 0
                path.write_text(json.dumps(case), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"rank {row['rank']}"):
                    audit(folder, arch, "llama3_70b", "backbone")
                row["unit_peak_bytes"] = original
                case["compute_and_network"]["endpoint_window_limits"][str(row["slot"])] *= 2
                path.write_text(json.dumps(case), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "endpoint_window_limits"):
                    audit(folder, arch, "llama3_70b", "backbone")

    def test_full_deepseek_minimum_rejects_wrong_prefix(self):
        request = DecodeRequest.for_model("deepseek_r1", 1, None, 2)
        proof = resident_lower_bound(load_model("deepseek_r1"), request, "tsp", load_hardware("tsp"), backbone=False)
        minimum = dict(lower=3173, upper=3173, global_minimum=3173, aggregate_lower=2929,
                       resident_partition_proof=proof)
        cap = dict(chip_capacity_bytes=230686720, logical_weight_lower_bound_bytes=670918967296,
                   logical_kv_bytes=4605416064, minimum=minimum)
        summary = dict(architecture="tsp", model="deepseek_r1", scope="full", active_chips=3173,
                       minimum_active_chips=3173)
        compute = dict(request=asdict(request), stages=compact_full_stages("deepseek_r1", "tsp"))
        audit_minimum(cap, summary, compute, 3173)
        proof["prefix_lower_bounds"][-1] = 0
        with self.assertRaisesRegex(ValueError, "full proof"):
            audit_minimum(cap, summary, compute, 3173)

    def test_untimed_full_tsp_has_no_verified_minimum(self):
        config = load_config("tsp")
        config["parameters"]["flight_ns"]["value"] = None
        config_dir = self.root / "missing_timing"
        config_dir.mkdir()
        (config_dir / "tsp_dragonfly.json").write_text(json.dumps(config), encoding="utf-8")
        folder = run_models(["--system", "--arch", "tsp", "--model", "llama3_70b",
                             "--config-dir", str(config_dir), "--output-dir", str(self.root / "results")])
        verdict = audit(folder, "tsp", "llama3_70b", "full")
        self.assertEqual(verdict["status"], "missing_parameters")
        self.assertIsNone(verdict["minimum_active_chips"])

    def test_latency_only_uniform_parallelism_plan_and_high_compute_preset(self):
        # 1. Uniform --pp/--tp override with --latency-only
        folder = run_models([
            "--system", "--backbone", "--arch", "ascend", "--model", "llama3_70b",
            "--pp", "1", "--tp", "4", "--latency-only",
            "--output-dir", str(self.root / "latency_only"),
        ])
        case = json.loads((folder / "ascend" / "llama3_70b" / "system.json").read_bytes())
        summary = case["summary"]
        self.assertEqual(summary["active_chips"], 4)
        self.assertIsNone(case["energy"])
        self.assertNotIn("modeled_energy_joules", summary)
        self.assertNotIn("energy_joules", case["action_counts"])
        expected_comm = summary["added_us_per_step"] / summary["system_us_per_step"]
        self.assertAlmostEqual(summary["comm_overhead_fraction"], expected_comm)
        self.assertTrue((folder / "summary.csv").is_file())
        self.assertTrue((folder / "latency.svg").is_file())
        # 2. Explicit --plan JSON override with --latency-only
        plan_path = self.root / "plan_tpu_tp4.json"
        plan_path.write_text(json.dumps([{"layers": [0, 80], "chips": [0, 1, 2, 3]}]), encoding="utf-8")
        plan_folder = run_models([
            "--system", "--backbone", "--arch", "tpu", "--model", "llama3_70b",
            "--plan", str(plan_path), "--latency-only",
            "--output-dir", str(self.root / "latency_plan"),
        ])
        plan_case = json.loads((plan_folder / "tpu" / "llama3_70b" / "system.json").read_bytes())
        self.assertEqual(plan_case["summary"]["active_chips"], 4)
        self.assertIsNone(plan_case["energy"])
        # 3. high_compute_stages preset invariants
        for arch in ("ascend", "tpu"):
            llama_stages = high_compute_stages("llama3_70b", arch, backbone=True)
            self.assertEqual(len(llama_stages), 1)
            self.assertEqual(len(llama_stages[0]["chips"]), 64)
            ds_stages = high_compute_stages("deepseek_r1", arch, backbone=True)
            self.assertEqual(len(ds_stages), 1)
            self.assertEqual(len(ds_stages[0]["chips"]), 64)
            self.assertEqual(len(ds_stages[0]["attention_chips"]), 64)
            self.assertEqual(len(ds_stages[0]["expert_groups"]), 16)
            self.assertTrue(all(len(g) == 4 for g in ds_stages[0]["expert_groups"]))
        for arch in ("tsp", "cim_tsp"):
            self.assertIsNone(high_compute_stages("llama3_70b", arch, backbone=True))
            self.assertEqual(high_compute_stages("llama3_70b", arch, backbone=False),
                             compact_full_stages("llama3_70b", arch))
        # 4. Invalid CLI option combinations fail cleanly
        for bad_args in (
            ["--latency-only"],
            ["--system", "--arch", "ascend", "--model", "llama3_70b", "--ep", "4"],
            ["--system", "--arch", "ascend", "--model", "llama3_70b", "--plan", str(plan_path), "--tp", "4"],
            ["--system", "--placement-profile", "high_compute", "--input-dir", str(self.input.parent)],
            ["--system", "--tp", "4"],
        ):
            with self.subTest(bad_args=bad_args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_models(bad_args)
