from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_models import main as run_models
from scripts.verify_issue6 import audit_timing
from src.models.chip import load_hardware
from src.models.config import DecodeRequest
from src.models.deepseek_model import run_deepseek_model
from src.models.llama_model import run_llama_model
from src.runtime.model_cli import write_model_reports
from src.system.report import check_pair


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
        compute = run_deepseek_model(DecodeRequest(2, 32, 1), "ascend", load_hardware("ascend"),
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
