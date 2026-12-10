"""Maintenance notes must stay separate from validated hardware model inputs."""
import copy
import json
from pathlib import Path
import unittest

from src.core.ascend.simulator import AscendSimulator
from src.core.tpu.simulator import TPUSimulator
from src.core.tsp.simulator import TSPSimulator
from src.core.cim_tsp.simulator import TSPCIMSimulator
from src.hardware.ascend import AscendSpec
from src.hardware.tpu import TPUSpec
from src.hardware.tsp import TSPSpec
from src.hardware.cim_tsp import TSPCIMSpec
from src.utils.cim_tsp_config import TSPCIMConfigLoader
from src.utils.workload import parse_workloads


ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    'ascend910_reference': (AscendSpec, AscendSimulator),
    'tpu_v4_reference': (TPUSpec, TPUSimulator),
    'tsp': (TSPSpec, TSPSimulator),
    'cim_tsp': (TSPCIMSpec, TSPCIMSimulator),
}


class ConfigDocumentationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {name: json.loads((ROOT/'configs/hardware'/f'{name}.json').read_text(encoding='utf-8'))
                   for name in PROFILES}
        cls.resolved = {**cls.raw, 'cim_tsp': TSPCIMConfigLoader().load_hardware_config()}

    def test_prose_fields_are_rejected_by_all_architectures(self):
        for name, (spec, _) in PROFILES.items():
            config = copy.deepcopy(self.resolved[name])
            config["_documentation"] = {"comment": "unexpected runtime key"}
            with self.subTest(name=name), self.assertRaises(ValueError):
                spec(config)
