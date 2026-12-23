"""Record the settings used by one whole-model Decode run."""
from copy import deepcopy

from ..hardware.cim_tsp import SHARED_PARAMETERS


def _hardware(kernels):
    arch, spec = kernels.arch, kernels.spec
    if arch == "ascend":
        return {
            "clock_freq_ghz": spec.clock_ghz,
            "chip": {**spec.chip, "architectural_cores": spec.architectural_cores},
            "memory": {name: {"usable_bytes": size, "physical_bytes": spec.physical_capacities[name]}
                       for name, size in spec.capacities.items()},
            "cube": {key: spec.parameters["cube." + key].value for key in ("m", "k", "n", "macs_per_cycle")},
            "vector": spec.vector_parameters,
            "transfers": spec.local_routes,
        }
    if arch in ("h100", "a100"):
        return {
            "clock_freq_ghz": spec.clock_ghz,
            "chip": {**spec.chip, "architectural_sms": spec.architectural_sms},
            "memory": {name: {"usable_bytes": size, "physical_bytes": spec.physical_capacities[name]}
                       for name, size in spec.capacities.items()},
            "tensor_core": {key: spec.parameters["tensor_core." + key].value
                            for key in ("units_per_sm", "m", "k", "n", "macs_per_cycle")},
            "vector": spec.vector_parameters,
            "transfers": spec.transfers,
        }
    if arch == "tpu":
        return spec.values

    native = spec.native_reference_spec if arch == "cim_tsp" else spec
    # Capacity uses whole MEM slices. Geometry and clock come from the live
    # attributes used by the kernels; service rates are read from values.
    tsp = {
        **native.values,
        "usable_mem_bytes": kernels.capacity * kernels.units,
        "clock_ghz": native.clock_freq_ghz,
        "hemispheres": kernels.units,
        "mem_slices_per_hemisphere": kernels.stripe,
        "superlanes": native.n_superlanes,
        "lanes_per_superlane": native.n_lanes_per_superlane,
        "planes_per_hemisphere": native.n_mxm_planes_per_hemisphere,
        "plane_dim": native.mxm_plane_dim,
        "supercell_dim": native.supercell_dim,
        "vxm_alus_per_lane": native.vxm_alus_per_lane,
        "streams_per_direction": native.n_streams_per_direction,
        "stream_width_bytes": native.stream_width_bytes,
    }
    if arch == "tsp":
        return tsp
    # The CIM memory planner also uses native plane and supercell geometry for padding.
    return {
        "topology": dict(spec.values),
        "macro": dict(spec.macro_spec.values),
        "shared_system": {key: tsp[key] for key in (*SHARED_PARAMETERS, "plane_dim", "supercell_dim")},
    }


def model_configuration(kernels, routing=None):
    """Use the same resolved objects as the kernels, including Python and CLI overrides."""
    spec, vector, blocks = kernels.spec, kernels.execution, kernels.block
    composite = vector.composite
    if composite is not None:
        composite = {**composite, "parameters": vector.composite_values}
    block_policy = {key: blocks.config[key] for key in ("schedule", "storage", "layout")}
    execution = {
        "gemm": spec.execution,
        "vector": {"policy": vector.policy, "composite": composite},
        "blocks": {**block_policy, "parameters": blocks.values},
    }
    if kernels.arch == "ascend":
        execution["vector"]["parameters"] = vector.values  # Ascend UB read/write bandwidth.
    return deepcopy({"hardware": _hardware(kernels), "execution": execution, "routing": routing})
