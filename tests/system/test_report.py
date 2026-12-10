from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_reports import write_model_reports
from src.system.report import check_pair, publish_case, sha, snapshot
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
        case_dir = cls.root / "system"
        publish_case(case_dir, cls.input, load_config("ascend"), {"input_origin": "external_pair"},
                     "ascend", "llama3_70b", "full", hardware=load_hardware("ascend"))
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
        network = deepcopy(self.network)
        event = next(e for e in network["events"] if e["kind"] == "pp_activation")
        event.update(shape=[1, 1], logical_tensor_bytes=1)
        with self.assertRaisesRegex(ValueError, "pp.*shape disagrees"):
            check_pair(self.compute, network, "ascend", "llama3_70b", "full")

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
