"""The hardware tree can be distributed and loaded independently."""
from pathlib import Path
import shutil
import tempfile
import unittest

from src.core.ascend.simulator import AscendSimulator
from src.core.tpu.simulator import TPUSimulator
from src.core.tsp.simulator import TSPSimulator
from src.core.cim_tsp.simulator import TSPCIMSimulator
from src.utils.ascend_config import AscendConfigLoader
from src.utils.tpu_config import TPUConfigLoader
from src.utils.tsp_config import TSPConfigLoader
from src.utils.cim_tsp_config import TSPCIMConfigLoader
from src.utils.workload import parse_workloads


ROOT = Path(__file__).resolve().parents[2]
class StandaloneHardwareTest(unittest.TestCase):
    def test_standalone_hardware_tree_reproduces_gemm_and_vector_services(self):
        def run(config_dir):
            a = AscendConfigLoader(config_dir).load_hardware('ascend910_reference.json')
            t = TPUConfigLoader(config_dir).load_hardware('tpu_v4_reference.json')
            loader = TSPConfigLoader(config_dir)
            n = loader.create_tsp_spec(loader.load_hardware_config())
            loader = TSPCIMConfigLoader(config_dir)
            c = loader.create_tsp_spec(loader.load_hardware_config())
            work = parse_workloads({'gemm': {'M': 7, 'K': 321, 'N': 641}, 'data_format': 'INT8'})[0]
            reports = [sim.simulate(work, mode='timing') for sim in (AscendSimulator(a), TPUSimulator(t))]
            reports.extend(sim.simulate(*work.shape, mode='timing') for sim in (TSPSimulator(n), TSPCIMSimulator(c)))
            services = [a.vector_service_cycles({'fp32_exp': 65}),
                        t.vector_service_cycles({'fp32_exp': 2049}),
                        n.vxm_service_cycles({'fp32_exp': 321})]
            return reports, services

        expected = run(ROOT/'configs')
        with tempfile.TemporaryDirectory() as directory:
            config_dir = Path(directory)/'configs'
            shutil.copytree(ROOT/'configs/hardware', config_dir/'hardware')
            self.assertEqual(run(config_dir), expected)
