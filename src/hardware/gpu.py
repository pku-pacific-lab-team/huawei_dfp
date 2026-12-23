"""NVIDIA GPU (Hopper H100 and future SKUs) SM/chip specifications and validation."""
from dataclasses import asdict, dataclass
from fractions import Fraction
import math

from .execution import read_execution
from .parameters import read_parameter


BUFFERS = ("SMEM", "RF")
ROUTES = ("hbm_to_l2", "l2_fill", "l2_to_smem", "hbm_to_smem", "smem_to_tc", "rf_to_smem", "smem_to_hbm")
GPU_ARCHS = ("h100", "a100")
SUPPORTED_MODELS = {"h100_analytical": "h100", "a100_analytical": "a100"}
VECTOR_OPERATION_COSTS = {
    "int32_add": "int32_add_cost",
    "fp32_add": "fp32_basic_op_cost",
    "fp32_mul": "fp32_basic_op_cost",
    "fp32_exp": "fp32_exp_cost",
    "fp32_rsqrt": "fp32_rsqrt_cost",
}
VECTOR_SERVICE_PARAMETERS = ("base_ops_per_cycle", *dict.fromkeys(VECTOR_OPERATION_COSTS.values()))


def require_fields(raw, keys, name):
    if not isinstance(raw, dict) or set(raw) != set(keys):
        raise ValueError(f"{name}: expected fields {sorted(keys)}")


@dataclass(frozen=True)
class Parameter:
    value: float | int | None
    unit: str
    scope: str

    @classmethod
    def read(cls, raw, unit, scope, name, *, integer=False, required=False):
        read_parameter(raw, name, unit, scope, integer=integer, required=required)
        return cls(**raw)


class GPUSpec:
    def __init__(self, config):
        model = config.get("model") if isinstance(config, dict) else None
        if type(config.get("schema_version") if isinstance(config, dict) else None) is not int or config["schema_version"] != 1 or model not in SUPPORTED_MODELS:
            raise ValueError("Expected GPU schema 1 and a supported model (h100_analytical, a100_analytical)")
        self.architecture = SUPPORTED_MODELS[model]
        self.model = model
        self.execution = read_execution(config.get("execution"), self.architecture)
        require_fields(config, ("execution", "schema_version", "model", "clock_freq_ghz",
                                "memory", "tensor_core", "vector", "transfers", "chip"), "hardware")
        self.config = config
        self.parameters = {}

        def read(raw, unit, scope, name, **kw):
            p = Parameter.read(raw, unit, scope, name, **kw)
            self.parameters[name] = p
            return p.value

        self.clock_ghz = read(config["clock_freq_ghz"], "GHz", "sm", "clock_freq_ghz")
        self.capacities, self.physical_capacities = {}, {}
        require_fields(config["memory"], BUFFERS, "memory")
        for name in BUFFERS:
            memory = config["memory"][name]
            require_fields(memory, ("physical_bytes", "usable_bytes"), f"memory.{name}")
            physical = read(memory["physical_bytes"], "byte", "sm", f"memory.{name}.physical_bytes", integer=True, required=True)
            usable = read(memory["usable_bytes"], "byte", "sm", f"memory.{name}.usable_bytes", integer=True, required=True)
            if usable > physical:
                raise ValueError(f"{name}: usable capacity exceeds physical capacity")
            self.physical_capacities[name], self.capacities[name] = physical, usable

        tc = config["tensor_core"]
        require_fields(tc, ("units_per_sm", "m", "k", "n", "macs_per_cycle"), "tensor_core")
        self.tensor_cores_per_sm = read(tc["units_per_sm"], "unit", "sm", "tensor_core.units_per_sm", integer=True, required=True)
        self.mma_m = read(tc["m"], "element", "sm", "tensor_core.m", integer=True, required=True)
        self.mma_k = read(tc["k"], "element", "sm", "tensor_core.k", integer=True, required=True)
        self.mma_n = read(tc["n"], "element", "sm", "tensor_core.n", integer=True, required=True)
        self.macs_per_cycle = read(tc["macs_per_cycle"], "MAC/cycle", "sm", "tensor_core.macs_per_cycle")

        vector = config["vector"]
        require_fields(vector, VECTOR_SERVICE_PARAMETERS, "vector")
        self.vector_parameters = {
            name: read(vector[name], "op/cycle" if name == "base_ops_per_cycle" else "equivalent_op/op",
                       "sm", "vector." + name) for name in VECTOR_SERVICE_PARAMETERS
        }

        require_fields(config["transfers"], ("smem_read_bpc", "smem_write_bpc"), "transfers")
        self.transfers = {
            name: read(config["transfers"][name], "byte/cycle", "sm", f"transfers.{name}")
            for name in ("smem_read_bpc", "smem_write_bpc")
        }

        chip = config["chip"]
        chip_fields = {
            "architectural_sms": ("sm", True),
            "l2_bytes": ("byte", True),
            "l2_bytes_per_cycle": ("byte/cycle", False),
            "hbm_physical_bytes": ("byte", True),
            "hbm_usable_bytes": ("byte", True),
            "hbm_bandwidth_bytes_per_second": ("byte/s", False),
        }
        require_fields(chip, chip_fields, "chip")
        self.chip = {
            key: read(chip[key], unit, "chip", f"chip.{key}", integer=integer,
                      required=key == "architectural_sms")
            for key, (unit, integer) in chip_fields.items()
        }
        self.architectural_sms = self.chip["architectural_sms"]
        physical, usable = self.chip["hbm_physical_bytes"], self.chip["hbm_usable_bytes"]
        if usable is not None and (physical is None or usable > physical):
            raise ValueError("HBM usable capacity requires physical capacity and cannot exceed it")

    @property
    def mma_mkn(self):
        return (self.mma_m, self.mma_k, self.mma_n)

    def require_count_capacities(self):
        missing = ["chip." + k for k in ("hbm_usable_bytes", "l2_bytes") if self.chip[k] is None]
        if missing:
            raise ValueError("Counting parameters missing: " + ", ".join(missing))
        if self.l2_capacity() <= 0:
            raise ValueError("L2 per-SM capacity must be positive after equal partition")

    def timing_parameter_names(self):
        return [
            "tensor_core.macs_per_cycle",
            "transfers.smem_read_bpc",
            "transfers.smem_write_bpc",
            "chip.hbm_bandwidth_bytes_per_second",
            "chip.l2_bytes_per_cycle",
            "chip.l2_bytes",
            "chip.architectural_sms",
            "clock_freq_ghz",
        ]

    def missing_timing(self):
        return [name for name in self.timing_parameter_names() if self.parameters[name].value is None]

    def require_timing(self):
        missing = self.missing_timing()
        if missing:
            raise ValueError("Timing parameters missing: " + ", ".join(missing))

    def hbm_service(self):
        bandwidth = self.chip["hbm_bandwidth_bytes_per_second"]
        share = Fraction(str(bandwidth)) / self.architectural_sms if bandwidth is not None else None
        bpc = share / (Fraction(str(self.clock_ghz)) * 10**9) if share is not None and self.clock_ghz is not None else None
        return share, bpc

    def l2_capacity(self):
        capacity = self.chip["l2_bytes"]
        return capacity // self.architectural_sms if capacity is not None else None

    def l2_service(self):
        rate = self.chip["l2_bytes_per_cycle"]
        return Fraction(str(rate)) / self.architectural_sms if rate is not None else None

    def route_services(self):
        _, hbm_bpc = self.hbm_service()
        l2_bpc = self.l2_service()
        smem_r = None if self.transfers["smem_read_bpc"] is None else Fraction(str(self.transfers["smem_read_bpc"]))
        smem_w = None if self.transfers["smem_write_bpc"] is None else Fraction(str(self.transfers["smem_write_bpc"]))
        return {
            "hbm_to_l2": hbm_bpc,
            "l2_fill": l2_bpc,
            "l2_to_smem": None if l2_bpc is None or smem_w is None else min(l2_bpc, smem_w),
            "hbm_to_smem": None if hbm_bpc is None or smem_w is None else min(hbm_bpc, smem_w),
            "smem_to_tc": smem_r,
            "rf_to_smem": smem_w,
            "smem_to_hbm": None if hbm_bpc is None or smem_r is None else min(hbm_bpc, smem_r),
        }

    def vector_service(self):
        v = self.vector_parameters
        base = v["base_ops_per_cycle"]
        return {
            "scope": "single_sm",
            "status": "analytical_compute_service",
            "resource_policy": "one_shared_vector_service",
            "base_ops_per_cycle": base,
            "operation_costs": {op: v[name] for op, name in VECTOR_OPERATION_COSTS.items()},
            "operation_rates_per_cycle": {
                op: None if base is None or v[name] is None else float(Fraction(str(base)) / Fraction(str(v[name])))
                for op, name in VECTOR_OPERATION_COSTS.items()
            },
            "gemm_operations": [],
            "nonlinear_included_in_gemm": False,
            "special_function_model": "algorithmic_work_proxy_not_native_instruction_timing",
            "missing_parameters": ["vector." + name for name in VECTOR_SERVICE_PARAMETERS if v[name] is None],
            "conditions": (
                "Standalone SM FP32/INT32 CUDA-core compute occupancy, not full operator latency. "
                "Rates share one SM budget and cannot be added. EXP/RSQRT use project-uniform algorithmic proxies. "
                "GEMM accumulates in Tensor Core / RF and does not invoke this service."
            ),
        }

    def vector_service_cycles(self, operation_counts):
        if not isinstance(operation_counts, dict):
            raise ValueError("Vector operation counts must be a dictionary")
        unknown = set(operation_counts) - VECTOR_OPERATION_COSTS.keys()
        if unknown:
            raise ValueError("Unsupported Vector operations: " + ", ".join(sorted(map(str, unknown))))
        if any(type(count) is not int or count < 0 for count in operation_counts.values()):
            raise ValueError("Vector operation counts must be nonnegative integers")
        active = {op: count for op, count in operation_counts.items() if count}
        if not active:
            return 0
        need = ("base_ops_per_cycle", *dict.fromkeys(VECTOR_OPERATION_COSTS[op] for op in active))
        missing = ["vector." + name for name in need if self.vector_parameters[name] is None]
        if missing:
            raise ValueError("Vector service parameters missing: " + ", ".join(missing))
        work = sum(count * Fraction(str(self.vector_parameters[VECTOR_OPERATION_COSTS[op]]))
                   for op, count in active.items())
        return math.ceil(work / Fraction(str(self.vector_parameters["base_ops_per_cycle"])))

    def derived(self):
        sm_ops = 2 * self.macs_per_cycle if self.macs_per_cycle is not None else None
        sm_tops = sm_ops * self.clock_ghz / 1000 if sm_ops is not None and self.clock_ghz is not None else None
        routes = self.route_services()
        bandwidths = {
            r: float(bw * self.clock_ghz * 8) if bw is not None and self.clock_ghz is not None else None
            for r, bw in routes.items()
        }
        return {
            "mac_ops": 2,
            "int8_mma_macs": self.mma_m * self.mma_k * self.mma_n,
            "sm_int8_ops_per_cycle": sm_ops,
            "sm_int8_peak_tops": sm_tops,
            "chip_int8_peak_tops": sm_tops * self.architectural_sms if sm_tops is not None else None,
            "route_bandwidth_gbps": bandwidths,
            "vector_service": self.vector_service(),
            "area_inventory": {
                "scope": "chip",
                "sm_count": self.architectural_sms,
                "tensor_cores_per_chip": self.architectural_sms * self.tensor_cores_per_sm,
                "sm_sram_bytes_by_level": {k: v * self.architectural_sms for k, v in self.physical_capacities.items()},
                "shared_l2_bytes": self.chip["l2_bytes"],
                "external_hbm_bytes": self.chip["hbm_physical_bytes"],
            },
            "status": "derived_from_declared_parameters; assumed_inputs_remain_assumed",
        }

    def provenance(self):
        return {name: asdict(p) for name, p in self.parameters.items()}
