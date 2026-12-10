import copy
import hashlib
import json
from pathlib import Path
import unittest

from src.hardware.vector import VectorExecution, load_vector_execution


ROOT = Path(__file__).resolve().parents[2]


class VectorConfigTest(unittest.TestCase):
    def test_shared_tsp_policy_and_ub_rates(self):
        profile = load_vector_execution("ascend")
        self.assertTrue(all(value > 0 for value in profile.values.values()))
        self.assertEqual(load_vector_execution("tsp").policy, load_vector_execution("cim_tsp").policy)

    def test_strict_profile_validation_and_detached_copy(self):
        original = load_vector_execution("ascend").config
        for path, value in ((["schema_version"], True), (["model"], "unknown"),
                            (["policies", "ascend", "schedule"], "overlap"),
                            (["policies", "ascend", "tile_elements"], 0),
                            (["parameters", "ascend_ub_read_bpc", "value"], float("nan")),
                            (["parameters", "ascend_ub_read_bpc", "scope"], "chip")):
            config = copy.deepcopy(original)
            location = config
            for key in path[:-1]:
                location = location[key]
            location[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                VectorExecution(config, "ascend")
        config = copy.deepcopy(original)
        parsed = VectorExecution(config, "ascend")
        config["policies"]["ascend"]["tile_elements"] = 1
        self.assertEqual(parsed.policy["tile_elements"], 1024)
