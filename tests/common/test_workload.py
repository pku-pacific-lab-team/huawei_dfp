from pathlib import Path
import unittest

from src.utils.tsp_config import TSPConfigLoader
from src.utils.cim_tsp_config import TSPCIMConfigLoader
from src.utils.workload import load_workload_config, parse_workloads


class WorkloadTest(unittest.TestCase):
    def config(self, fmt="BF16"):
        return {"gemm": {"M": 16, "K": 32, "N": 16}, "data_format": fmt}

    def test_declaration_and_override(self):
        self.assertEqual(parse_workloads(self.config())[0].data_format, "BF16")
        workloads = parse_workloads(self.config(), ["INT8", "FP16"])
        self.assertEqual([w.data_format for w in workloads], ["INT8", "FP16"])
        self.assertTrue(all(w.format_overridden for w in workloads))
        self.assertEqual(workloads[0].output_dtype, "INT32")
        self.assertEqual(workloads[1].output_dtype, "FP32")

    def test_invalid_or_unsupported_semantics_are_rejected(self):
        for value in (0, -1, True, 1.5):
            config = self.config()
            config["gemm"]["M"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_workloads(config)
        for field, value in (("data_format", "bad"), ("output_dtype", "FP16"),
                             ("custom_overheads", {"x": 1}), ("transpose_a", True)):
            config = self.config()
            config[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_workloads(config)
        config = self.config()
        del config["gemm"]["K"]
        with self.assertRaises(ValueError):
            parse_workloads(config)

    def test_all_loaders_share_shape_and_validation(self):
        for loader in (TSPConfigLoader(), TSPCIMConfigLoader()):
            self.assertEqual(loader.get_workload(self.config()), (16, 32, 16))
            with self.assertRaises(ValueError):
                loader.get_workload({"gemm": {}, "data_format": "INT8"})

    def test_single_int8_preset_and_loader_defaults(self):
        root = Path(__file__).resolve().parents[2] / "configs"
        self.assertEqual(sorted(p.name for p in (root / "workload").glob("*.json")), ["tiny_gemm.json"])
        config = load_workload_config("tiny_gemm.json", root)
        task = parse_workloads(config)[0]
        self.assertEqual(task.shape, (512, 256, 512))
        self.assertEqual((task.data_format, task.accumulation_dtype, task.output_dtype), ("INT8", "INT32", "INT32"))
        self.assertFalse(task.format_overridden)
        for loader in (TSPConfigLoader(), TSPCIMConfigLoader()):
            self.assertEqual(loader.load_workload_config(), config)
