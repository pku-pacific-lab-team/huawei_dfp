"""Generate compute and memory estimates and draft energy coefficient profiles."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from shutil import copyfile

import yaml

from check_issue5_energy_mapping import MAPPING, RESULTS, check_mapping
from smoke_issue5_energy_toolchain import FIXTURE, ROOT, evaluate_fixture
from src.hardware.macro import CIMMacroSpec


HARDWARE = ROOT / "configs/hardware"
DIGITAL_MACS = (("ascend", "cube"), ("tpu", "mxu"), ("tsp", "mxm"))
CACTI_NODE_NM = 22
LOGIC_REFERENCE_VOLTAGE_V = 0.8
LOGIC_SCALING_SOURCE = (
    "https://github.com/Accelergy-Project/hwcomponents/blob/"
    "e67d7f10ee7210d265300d092d25e1b5f82dafba/hwcomponents/scaling/techscaling.py"
)
CACTI_SCALING_SOURCE = (
    "https://github.com/Accelergy-Project/accelergy-cacti-plug-in/blob/"
    "291018b12cc9cd467168973fc47528670e1480ce/cacti_wrapper.py#L222-L255"
)
# Stillmaker–Baas (a, b, c) coefficients used by the corrected hwcomponents
# interpolation. Only the brackets needed for the source and target are copied.
LOGIC_ENERGY_POLYNOMIALS = {
    10: (0.2068, -0.09311, 0.02375),
    14: (0.2363, -0.09675, 0.02239),
    32: (0.9559, -0.7823, 0.471),
    45: (1.103, -0.362, 0.2767),
}
# Each step lists Aladdin datapath invocations and accesses to 32-bit operand
# and result registers at its boundary. Pipeline-internal registers stay in
# the primitive estimates.
VECTOR_STEPS = {
    "int32_add": {"accumulator": 1, "register": 3},
    "fp32_add": {"fp32_adder": 1, "register": 3},
    "fp32_sub": {"fp32_adder": 1, "register": 3},
    "fp32_mul": {"fp32_multiplier": 1, "register": 3},
    "int32_sub_constant": {"accumulator": 1, "register": 2},
    "shift_constant": {"shifter": 1, "register": 2},
    "round_to_int": {"accumulator": 1, "shifter": 1, "bitwise": 1, "register": 7},
    "scale_exponent": {"accumulator": 1, "bitwise": 1, "register": 5},
    "reciprocal_seed": {"accumulator": 1, "register": 2},
}
VECTOR_OPERATIONS = {
    "int32_add": {"int32_add": 1},
    "fp32_add": {"fp32_add": 1},
    "fp32_sub": {"fp32_sub": 1},
    "fp32_mul": {"fp32_mul": 1},
    "fp32_exp": {
        "fp32_mul": 7, "fp32_add": 5, "fp32_sub": 1,
        "round_to_int": 1, "scale_exponent": 1,
    },
    "fp32_rcp": {"fp32_mul": 4, "fp32_sub": 2, "reciprocal_seed": 1},
    "fp32_rsqrt": {
        "fp32_mul": 8, "fp32_sub": 2, "int32_sub_constant": 1, "shift_constant": 1,
    },
    "fp32_max": {"fp32_add": 1},
    "boundary_to_fp32": {"fp32_add": 1},
    # The MAX proxy is used twice, once for each clamp bound.
    "boundary_to_int8": {"fp32_mul": 1, "round_to_int": 1, "fp32_add": 2},
}
CONVERSION_ATTRIBUTES = {"precision_policy": "mixed_source_proxy"}
HBM2_PRIOR = {
    "source": "https://github.com/Bwoah-Kimi/attacc_simulator_mod/blob/"
              "9d23e0266d36408610e0212823e5219bcda36e0a/src/config.py#L27-L52",
    "locator": "AttAcc ENERGY_TABLE['GPU']['mem']",
    "underlying_reference": "https://doi.org/10.1145/3123939.3124545",
    "memory_technology": "HBM",
    "energy_pj_per_bit": 3.59,
    "components_pj_per_bit": {
        "activate_precharge": 0.11,
        "cell_read_write": 0.44,
        "column_decoder_to_bank_group_mux": 1.01,
        "bank_group_mux_to_global_io_mux": 1.23,
        "tsv": 0.5,
        "silicon_interposer_io": 0.3,
    },
    "scope": "AttAcc's dynamic GPU HBM access proxy, including activation/precharge, "
             "internal data movement, TSVs and interposer I/O. The table has no separate ECC term.",
    "model_assumption": "Apply the GPU HBM value to reads and writes per modeled payload bit. "
                        "Host logic scaling, host memory controller logic, standby and refresh "
                        "are outside this estimate.",
}
CIM_ARRAY_MAC_REFERENCE = {
    "source": "https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/"
              "18c3bd6b66d71027de85e4f04d1b024ef924a9d6/"
              "tools/qwen3_ffn_cim_eval/cim_energy_7nm.corsair.json#L28-L35",
    "source_entry": "actions.cim.array_mac.entries.int8",
    "source_operating_point": {"process_nm": 7, "voltage_v": 0.8, "frequency_hz": 800_000_000},
    "tops_per_w": 30.3,
    "ops_per_mac": 2,
    "energy_pj_per_mac": 2 / 30.3,
    "scope": "CIM INT8 array MAC only, as declared by the Qwen3 FFN source profile.",
    "assumption": "Use the Qwen3 FFN project-selected value at its source conditions. "
                  "Corsair 6 nm silicon is context for that choice. Readout and weight "
                  "programming retain their separate energy coefficients.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def coefficient_key(architecture, component, action, attributes=None):
    return architecture, component, action, tuple(sorted((attributes or {}).items()))


def interpolate_logic_energy(node, low, high, voltage):
    if not low <= node <= high:
        raise ValueError(f"Logic node {node} nm is outside the {low}–{high} nm bracket")
    low_coeffs = LOGIC_ENERGY_POLYNOMIALS[low]
    high_coeffs = LOGIC_ENERGY_POLYNOMIALS[high]
    fraction = (node - low) / (high - low)
    coefficients = [
        low_value + fraction * (high_value - low_value)
        for low_value, high_value in zip(low_coeffs, high_coeffs)
    ]
    a, b, c = coefficients
    return a * voltage**2 + b * voltage + c


def scaling_rules(source_logic_nm, operating_point):
    target_nm = operating_point["process_nm"]
    reference_v = LOGIC_REFERENCE_VOLTAGE_V
    source_energy = interpolate_logic_energy(source_logic_nm, 32, 45, reference_v)
    target_energy = interpolate_logic_energy(target_nm, 10, 14, reference_v)
    return {
        "digital_logic": {
            "scaling_source": LOGIC_SCALING_SOURCE,
            "source_process_nm": source_logic_nm,
            "target_process_nm": target_nm,
            "reference_voltage_v": reference_v,
            "source_voltage_v": None,
            "independent_voltage_factor": 1.0,
            "voltage_assumption": "Common model reference on both nodes. The Aladdin CSV "
                                  "does not specify a source VDD.",
            "polynomial_coefficients_abc_by_node_nm": LOGIC_ENERGY_POLYNOMIALS,
            "formula": "P(target_node, Vref) / P(source_node, Vref), "
                       "P = a*Vref^2 + b*Vref + c, interpolated over node",
            "scaling_factor": target_energy / source_energy,
        },
        "ordinary_sram": {
            "scaling_source": CACTI_SCALING_SOURCE,
            "source_process_nm": CACTI_NODE_NM,
            "target_process_nm": target_nm,
            "source_voltage_v": 0.8,
            "independent_voltage_factor": 1.0,
            "voltage_assumption": "Use the CACTI below-22 nm extrapolation as implemented, "
                                  "with no separate voltage adjustment.",
            "formula": "sqrt(target_node / source_node)",
            "scaling_factor": math.sqrt(target_nm / CACTI_NODE_NM),
        },
        "cim_array_sram": {
            "scaling_source": CACTI_SCALING_SOURCE,
            "source_process_nm": CIM_ARRAY_MAC_REFERENCE["source_operating_point"]["process_nm"],
            "target_process_nm": target_nm,
            "source_voltage_v": CIM_ARRAY_MAC_REFERENCE["source_operating_point"]["voltage_v"],
            "independent_voltage_factor": 1.0,
            "voltage_assumption": "Apply the CACTI below-22 nm SRAM sqrt(target_node / source_node) "
                                  "scaling rule to scale the 7 nm SRAM-CIM array MAC reference to 12 nm.",
            "formula": "sqrt(target_node / source_node)",
            "scaling_factor": math.sqrt(target_nm / CIM_ARRAY_MAC_REFERENCE["source_operating_point"]["process_nm"]),
        },
    }


def representative_srams():
    ascend = read_json(HARDWARE / "ascend910_reference.json")
    tpu = read_json(HARDWARE / "tpu_v4_reference.json")["parameters"]
    cim = read_json(HARDWARE / "tsp_cim.json")
    tsp = read_json(HARDWARE / cim["native_reference"])["parameters"]
    tsp_tiles = tsp["mem_tiles_per_slice"]["value"]
    tsp_width, remainder = divmod(tsp["mem_read_bpc"]["value"], tsp_tiles)
    if remainder or tsp["mem_write_bpc"]["value"] != tsp_width * tsp_tiles:
        raise ValueError("TSP MEM needs separate read/write geometries")
    specifications = (
        ("ascend_l2", [("ascend", "l2")], "ascend910_reference.json", ["chip.l2_bytes"],
         "chip", ascend["chip"]["l2_bytes"]["value"], 256, 128,
         "Exploratory 256-bank decomposition of the chip-level capacity. "
         "Banking and access width are assumptions. The core share is an allocation."),
        ("ascend_ub", [("ascend", "ub")], "ascend910_reference.json",
         ["memory.UB.physical_bytes", "vector.base_ops_per_cycle"],
         "core", ascend["memory"]["UB"]["physical_bytes"]["value"], 8, 256,
         "Assume eight banks, with 32 bytes each per full access. "
         "This sums to the configured Vector service width of 256 bytes; physical banking is unknown."),
        ("tpu_vmem", [("tpu", "shared_sram")], "tpu_v4_reference.json",
         ["parameters.vmem_physical_bytes", "parameters.vmem_bandwidth_bytes_per_second",
          "parameters.clock_hz", "parameters.cmem_physical_bytes"],
         "tensorcore", tpu["vmem_physical_bytes"]["value"], 32, 256,
         "Assume 32 banks at 32 bytes/access to match the modeled VMEM width of "
         "1024 bytes/cycle. Use VMEM as the shared CMEM/VMEM proxy per the mapping."),
        ("tsp_mem", [("tsp", "mem"), ("tsp_cim", "mem")], cim["native_reference"],
         ["parameters.memory_tile_bytes", "parameters.banks_per_memory_tile",
          "parameters.mem_read_bpc", "parameters.mem_write_bpc", "parameters.mem_tiles_per_slice"],
         "memory_tile", tsp["memory_tile_bytes"]["value"], tsp["banks_per_memory_tile"]["value"],
         8 * tsp_width,
         "Use one of the two equal banks in a MEM tile. Width is the tile's "
         "one-direction share of a full slice transfer; CIM-TSP uses the same MEM."),
    )
    queries = {}
    for name, keys, hardware, fields, scope, capacity, banks, width, evidence in specifications:
        depth, remainder = divmod(capacity * 8, banks * width)
        if remainder or width % 8:
            raise ValueError(f"Invalid representative SRAM geometry for {name}")
        queries[name] = {
            "coefficient_components": keys,
            "hardware_config": f"configs/hardware/{hardware}",
            "hardware_fields": fields,
            "configured_capacity_scope": scope,
            "configured_capacity_bytes": capacity,
            "reference_bank_count": banks,
            "geometry_evidence": evidence,
            "query": {
                "technology": CACTI_NODE_NM, "width": width, "depth": depth,
                "n_banks": 1, "n_rw_ports": 1,
            },
        }
    queries["cim_result_buffer"] = {
        "coefficient_components": [("tsp_cim", "cim_result_buffer")],
        "configured_capacity_scope": "one_core_result_buffer_slot",
        "configured_capacity_bytes": 768,
        "reference_bank_count": 1,
        "geometry_source": "https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/"
                           "7383ae43cefcddc04d01c189794356ca62eb7101/"
                           "docs/legacy/patent-idea-review.md#L530-L539",
        "access_width_source": "https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/"
                               "0478d7c2512abb6f7e82ef58383089b2b4d2da25/"
                               "tools/qwen3_ffn_cim_eval/cacti_direct.py#L64-L65",
        "geometry_evidence": "Use one 768-byte Core result buffer slot and the Qwen3 FFN "
                             "64-bit reference access. Each reduced result is written and "
                             "read once in one slot of the ping-pong buffer.",
        "query": {
            "technology": CACTI_NODE_NM, "width": 64, "depth": 96,
            "n_banks": 1, "n_rw_ports": 1,
        },
    }
    macro_file = cim["macro_reference"]
    macro = CIMMacroSpec.from_dict(read_json(HARDWARE / macro_file))
    bank_depth = macro.block_k_dim
    bank_width = macro.values["columns_per_subarray"]
    banks = macro.values["banks_per_context"]
    query_width, query_depth = max(bank_width, 32), max(bank_depth, 64)
    queries["cim_weight_bank"] = {
        "coefficient_components": [],
        "hardware_config": f"configs/hardware/{macro_file}",
        "hardware_fields": ["parameters.banks_per_context", "parameters.subarrays_per_bank",
                            "parameters.columns_per_subarray", "parameters.write_wordline_bytes"],
        "context_bytes": macro.context_bytes,
        "banks_per_context": banks,
        "wordline_bytes": macro.values["write_wordline_bytes"],
        "bank_geometry": {"width": bank_width, "depth": bank_depth},
        "geometry_evidence": "One LW wordline writes every N bank of the selected weight context. "
                             "Each bank writes one row at its full local width.",
        "query": {
            "technology": CACTI_NODE_NM, "width": query_width, "depth": query_depth,
            "n_banks": 1, "n_rw_ports": 1,
        },
        "size_interpolation": {
            "source": "https://github.com/Accelergy-Project/accelergy-cacti-plug-in/blob/"
                      "291018b12cc9cd467168973fc47528670e1480ce/cacti_wrapper.py#L175-L209",
            "width_factor": 0.7 * (bank_width / query_width) + 0.3,
            "depth_factor": (bank_depth / query_depth) ** 0.78,
        },
    }
    return queries


def source_links(records, srams, target_period_ns):
    energies = {(row["component"], row["action"]): row for row in records}
    reg_per_bit = energies["register", "access"]["ert_energy_pj_per_access"] / 32.0
    pe_register_bits = 8 * 2 + 8 * 1 + 32 * 2  # activation 1R+1W (16b) + weight 1R (8b) + psum 1R+1W (64b)
    pe_register_energy = pe_register_bits * reg_per_bit
    arithmetic = {
        "scope": "Systolic PE dynamic energy per active INT8 MAC (no M-padding): one 8x8 multiply, "
                 "one 32-bit accumulate, and PE-internal pipeline registers (activation 8b 1R+1W, "
                 "stationary weight 8b 1R, partial sum 32b 1R+1W = 88 register bits/MAC).",
        "formula": "E_int8_multiply + E_int32_add + (88 / 32) * E_reg32",
        "arithmetic_energy_pj_per_mac": (
            energies["multiplier", "access"]["ert_energy_pj_per_access"]
            + energies["accumulator", "access"]["ert_energy_pj_per_access"]
        ),
        "pe_register_bits_per_mac": pe_register_bits,
        "pe_register_energy_pj_per_mac": pe_register_energy,
        "energy_pj_per_mac": (
            energies["multiplier", "access"]["ert_energy_pj_per_access"]
            + energies["accumulator", "access"]["ert_energy_pj_per_access"]
            + pe_register_energy
        ),
        "excluded": "Named SRAM banks, stream interconnects, inter-chip links, and static leakage/background power.",
    }
    links = {}
    for architecture, component in DIGITAL_MACS:
        links[coefficient_key(architecture, component, "int8_mac")] = {
            "source_ref": "source-estimates.json#/digital_mac_arithmetic",
            "source_value": arithmetic["energy_pj_per_mac"],
            "source_use": "systolic_pe_arithmetic_and_registers",
            "scaling_rule": "digital_logic",
            "timing": {
                "target_period_ns": target_period_ns,
                "source_table_latency_ns": energies["multiplier", "access"]["table_latency_ns"],
                "status": "unverified",
            },
        }
    for name, sram in srams.items():
        for architecture, component in sram["coefficient_components"]:
            for action in ("read", "write"):
                row = energies[name, action]
                cycle_ns = row["random_cycle_ns"]
                key = coefficient_key(architecture, component, action)
                links[key] = {
                    "source_ref": f"source-estimates.json#/sram/{name}/{action}",
                    "source_value": row["energy_pj_per_byte"],
                    "unit_conversion": "nJ/access * 1000 / (reference width in bits / 8)",
                    "source_use": "full_width_sram_endpoint_proxy",
                    "scaling_rule": "ordinary_sram",
                    "timing": {
                        "target_period_ns": target_period_ns,
                        "proxy_random_cycle_ns": cycle_ns,
                        "basis": "The CACTI plug-in carries forward the 22 nm random cycle time.",
                        "fits_proxy_period": cycle_ns <= target_period_ns,
                    },
                }
    links[coefficient_key("tsp_cim", "macro", "int8_mac")] = {
        "source_ref": "source-estimates.json#/cim_array_mac_reference",
        "source_value": CIM_ARRAY_MAC_REFERENCE["energy_pj_per_mac"],
        "unit_conversion": "2 OPS/MAC / (30.3 TOPS/W), scaled from 7 nm to 12 nm via SRAM sqrt(12/7) rule",
        "source_use": "cim_array_mac_project_reference_sram_scaled",
        "origin": "project_reference",
        "scaling_rule": "cim_array_sram",
    }
    weight_bank = srams["cim_weight_bank"]
    interpolation = weight_bank["size_interpolation"]
    bank_access_pj = {
        action: (energies["cim_weight_bank", action]["energy_pj_per_access"]
                 * interpolation["width_factor"] * interpolation["depth_factor"])
        for action in ("read", "write")
    }
    links[coefficient_key("tsp_cim", "macro", "weight_program")] = {
        "source_ref": "source-estimates.json#/sram/cim_weight_bank/write",
        "source_value": bank_access_pj["write"] / (weight_bank["bank_geometry"]["width"] / 8),
        "unit_conversion": "pJ/reference write * width factor * depth factor / bytes per target bank write",
        "source_use": "cim_context_bank_write_proxy",
        "assumption": "Sum one write at each N bank of the selected context. The coefficient is normalized "
                      "by the bytes written across those banks. Host MEM and transport are outside this proxy.",
        "scaling_rule": "ordinary_sram",
    }
    links[coefficient_key("tsp_cim", "macro", "context_switch")] = {
        "source_ref": "source-estimates.json#/sram/cim_weight_bank/read",
        "source_value": bank_access_pj["read"],
        "unit_conversion": "pJ/reference read * width factor * depth factor; one local bank read per context switch",
        "source_use": "cim_context_selection_sram_read_proxy",
        "assumption": "Use one full-width read of a single bank of the selected weight context "
                      "as the proxy for a Macro context switch. This proxy charges the selector "
                      "event, not a read of weight data or a shared MEM access.",
        "scaling_rule": "ordinary_sram",
    }
    for architecture in ("ascend", "tpu"):
        for action in ("read", "write"):
            links[coefficient_key(architecture, "hbm", action)] = {
                "source_ref": "source-estimates.json#/hbm2_access",
                "source_value": HBM2_PRIOR["energy_pj_per_bit"],
                "source_use": "attacc_gpu_hbm_access_proxy",
                "origin": "literature_proxy",
                "target_evidence": "source_operating_point",
            }
    return arithmetic, links


def vector_source_estimates(digital_primitives):
    """Materialize primitive work at each step of the configured algorithmic proxy."""
    estimates = {}
    for operation, steps in VECTOR_OPERATIONS.items():
        count_unit = "element" if operation in ("boundary_to_fp32", "boundary_to_int8") else "op"
        subtotal_key = f"subtotal_pj_per_{count_unit}"
        counts = Counter()
        for step, repetitions in steps.items():
            counts.update({
                primitive: count * repetitions
                for primitive, count in VECTOR_STEPS[step].items()
            })
        breakdown = {}
        for primitive, count in counts.items():
            primitive_energy = digital_primitives[primitive]["energy_pj_per_access"]
            breakdown[primitive] = {
                "source_ref": f"#/digital_primitives/{primitive}",
                "count": count,
                subtotal_key: count * primitive_energy,
            }
        estimates[operation] = {
            "steps": steps,
            "unit": f"pJ/{count_unit}",
            "primitive_breakdown": breakdown,
            f"energy_pj_per_{count_unit}": sum(item[subtotal_key] for item in breakdown.values()),
        }
    return estimates


def vector_source_links(audit, estimates, target_period_ns):
    links = {}
    for entry in audit["coefficient_requirements"]:
        architecture, component, action = entry["architecture"], entry["component"], entry["action"]
        attributes = entry["attributes"]
        if action not in estimates:
            continue
        if (entry["boundary"] == "conversion" and component in ("vector", "vxm")
                and attributes == CONVERSION_ATTRIBUTES):
            source_use = "mixed_source_conversion_proxy"
        elif (entry["boundary"] == "vector_op" and not attributes
              and (component in ("vector", "vxm")
                   or (architecture, component, action)
                   == ("tsp_cim", "inter_superlane_reduction", "int32_add"))):
            source_use = "shared_vector_datapath_proxy"
        else:
            continue
        estimate = estimates[action]
        if estimate["unit"] != entry["unit"]:
            raise ValueError(f"Energy unit for {action} differs from the audited action mapping")
        count_unit = estimate["unit"].split("/", 1)[1]
        links[coefficient_key(architecture, component, action, attributes)] = {
            "source_ref": f"source-estimates.json#/vector_operations/{action}",
            "source_value": estimate[f"energy_pj_per_{count_unit}"],
            "source_use": source_use,
            "scaling_rule": "digital_logic",
            "timing": {
                "target_period_ns": target_period_ns,
                "status": "unverified",
                "basis": "Energy estimate for the existing analytical Vector/VXM schedule.",
            },
        }
    return links


def register_transfer_models(audit, register):
    word_bits = register["query"]["width"]
    energy_per_access = register["energy_pj_per_access"]
    energy_per_bit = energy_per_access / word_bits
    stream = {
        "source_ref": "#/digital_primitives/register",
        "word_bits": word_bits,
        "updates_per_word": 1,
        "energy_pj_per_access": energy_per_access,
        "energy_pj_per_bit": energy_per_bit,
        "assumption": "One equivalent register update per transferred word on each counted "
                      "stream segment. Wire/routing energy and the physical hop count "
                      "are outside this proxy. Source and destination storage are separate.",
    }
    weight_install = {
        "source_ref": "#/digital_primitives/register",
        "word_bits": word_bits,
        "writes_per_word": 1,
        "energy_pj_per_access": energy_per_access,
        "energy_pj_per_byte": energy_per_bit * 8,
        "assumption": "Count one MXM-local destination register write per word loaded by LW. "
                      "MEM reads, stream transfers and IW bank selection are separate.",
    }
    psum_register_accesses = VECTOR_STEPS["int32_add"]["register"]
    psum_registers = {
        "source_ref": "#/digital_primitives/register",
        "word_bits": word_bits,
        "register_accesses_per_add": psum_register_accesses,
        "energy_pj_per_op": psum_register_accesses * energy_per_access,
        "assumption": "Use the register portion of the same INT32 ADD proxy as CIM-TSP, "
                      "covering two operand reads and one result write. The native MXM MAC "
                      "arithmetic budget already includes the adder.",
    }
    links = {
        coefficient_key("tsp", "inter_superlane_reduction", "register_access"): {
            "source_ref": "source-estimates.json#/mxm_psum_registers",
            "source_value": psum_registers["energy_pj_per_op"],
            "unit_conversion": "3 register accesses per modeled INT32 PSUM add",
            "source_use": "mxm_psum_register_proxy",
            "scaling_rule": "digital_logic",
        },
        coefficient_key("tsp", "weight_buffer_to_mxm", "install"): {
            "source_ref": "source-estimates.json#/mxm_weight_install",
            "source_value": weight_install["energy_pj_per_byte"],
            "unit_conversion": "pJ/register write / (word width in bits / 8)",
            "source_use": "mxm_weight_register_write_proxy",
            "scaling_rule": "digital_logic",
        },
        coefficient_key("tsp_cim", "cim_input_register", "read"): {
            "source_ref": "source-estimates.json#/digital_primitives/register",
            "source_value": energy_per_bit * 8,
            "unit_conversion": "pJ/register access / (word width in bits / 8)",
            "source_use": "cim_peripheral_input_register_read_proxy",
            "assumption": "Use one 32-bit Aladdin register access as a read proxy per four captured bytes. "
                          "MEM reads, streams and array operations are charged separately.",
            "scaling_rule": "digital_logic",
        },
    }
    for entry in audit["coefficient_requirements"]:
        if entry["boundary"] != "stream":
            continue
        if entry["unit"] != "pJ/bit" or entry["input_bases"] != ["padded"]:
            raise ValueError("The stream register estimate requires padded payload bits")
        key = coefficient_key(entry["architecture"], entry["component"],
                              entry["action"], entry["attributes"])
        links[key] = {
            "source_ref": "source-estimates.json#/stream_register_transfer",
            "source_value": stream["energy_pj_per_bit"],
            "unit_conversion": "pJ/register update / word width in bits",
            "source_use": "single_stage_stream_register_proxy",
            "scaling_rule": "digital_logic",
        }
    return {"stream_register_transfer": stream, "mxm_weight_install": weight_install,
            "mxm_psum_registers": psum_registers}, links


def ascend_sram_route_model(ub):
    read_energy = ub["read"]["energy_pj_per_byte"]
    write_energy = ub["write"]["energy_pj_per_byte"]
    routes = {
        "l1_to_l0a": {"read_endpoint": "L1", "write_endpoint": "L0A"},
        "l1_to_l0b": {"read_endpoint": "L1", "write_endpoint": "L0B"},
        "l0c_to_ub": {"read_endpoint": "L0C", "write_endpoint": "UB"},
    }
    estimate = {
        "read_source": "#/sram/ascend_ub/read",
        "write_source": "#/sram/ascend_ub/write",
        "energy_pj_per_byte": read_energy + write_energy,
        "routes": routes,
        "assumption": "Use Ascend UB as the common local SRAM proxy. Each modeled route "
                      "byte incurs one source read and one destination write.",
    }
    links = {
        coefficient_key("ascend", route, "transfer"): {
            "source_ref": "source-estimates.json#/ascend_sram_routes",
            "source_value": estimate["energy_pj_per_byte"],
            "source_use": "local_sram_endpoint_proxy",
            "scaling_rule": "ordinary_sram",
        }
        for route in routes
    }
    return estimate, links


def write_target_drafts(output, audit, links, rules, digital_primitives):
    profiles = {}
    conversions = []
    # Append new estimates in introduction order to preserve derivation references.
    appended_boundaries = {"cim_activation_capture": 1, "cim_context_switch": 1, "mxm_psum_registers": 2}
    requirements = sorted(audit["coefficient_requirements"],
                          key=lambda entry: appended_boundaries.get(entry["boundary"], 0))
    for entry in requirements:
        coefficient = dict(entry)
        architecture = coefficient.pop("architecture")
        key = coefficient_key(architecture, coefficient["component"],
                              coefficient["action"], coefficient["attributes"])
        if key not in links:
            continue
        link = links[key]
        rule = rules.get(link.get("scaling_rule"), {})
        factor = rule.get("scaling_factor")
        scaled_estimate = link["source_value"] * factor if factor is not None else None
        index = len(conversions)
        coefficient["derivation_ref"] = f"target-conversions.json#/rows/{index}"
        if "reason" in link:
            coefficient["reason"] = link["reason"]
        elif link.get("target_evidence") == "source_operating_point":
            coefficient.update(value=link["source_value"], status="available",
                               origin=link["origin"], target_evidence=link["target_evidence"])
        else:
            coefficient.update(value=scaled_estimate, status="available",
                               origin=link.get("origin", "estimator_backed"), target_evidence="scaled_estimate")
        conversions.append({
            "architecture": architecture,
            "component": coefficient["component"],
            "action": coefficient["action"],
            "attributes": coefficient["attributes"],
            "unit": coefficient["unit"],
            **link,
            "scaling_factor": factor,
            "scaling_source": rule.get("scaling_source"),
            "scaled_estimate": scaled_estimate,
            "target_value": coefficient["value"],
            "status": coefficient["status"],
        })
        profiles.setdefault(architecture, []).append(coefficient)
    if len(conversions) != len(links):
        raise ValueError("Representative query keys differ from the audited action mapping")
    logic_factor = rules["digital_logic"]["scaling_factor"]
    primitive_conversions = {
        name: {
            "source_ref": f"source-estimates.json#/digital_primitives/{name}",
            "unit": "pJ/access",
            "source_value": row["energy_pj_per_access"],
            "scaling_rule": "digital_logic",
            "scaled_estimate": row["energy_pj_per_access"] * logic_factor,
            "timing_status": "unverified",
        }
        for name, row in digital_primitives.items()
    }
    write_json(output / "target-conversions.json", {
        "operating_point": audit["operating_point"],
        "scaling_rules": rules,
        "digital_primitives": primitive_conversions,
        "rows": conversions,
    })
    for architecture, coefficients in profiles.items():
        write_json(output / f"{architecture}.draft-profile.json", {
            "schema_version": 1,
            "architecture": architecture,
            "operating_point": audit["operating_point"],
            "accounting_policy": audit["accounting_policy"],
            "primary_source_family": (
                "accelergy_aladdin_cacti_with_independent_cim_macro"
                if architecture == "tsp_cim" else "accelergy_aladdin_cacti"
            ),
            "coefficients": coefficients,
        })
    return len(conversions), sum(row["status"] == "available" for row in conversions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=RESULTS / "action_inventory.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/issue5/energy-priors")
    parser.add_argument("--freeze-profiles", type=Path,
                        help="Export complete runtime profiles and their provenance to this directory")
    args = parser.parse_args()
    audit = check_mapping(read_json(args.inventory), read_json(MAPPING))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    srams = representative_srams()
    fixture = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    arch = fixture["architecture"]["subtree"][0]
    arch["name"] = "representative"
    arch["local"] = [item for item in arch["local"] if item["class"] != "SRAM"]
    for name, kind, attributes in (
        ("fp32_adder", "fpadder", {"exponent": 8, "mantissa": 24}),
        ("fp32_multiplier", "fpmultiplier", {"exponent": 8, "mantissa": 24}),
        ("bitwise", "bitwise", {"width": 32}),
    ):
        arch["local"].append({"name": name, "class": kind, "attributes": attributes})
        fixture["classes"].append({"name": kind, "attributes": {}, "actions": [{"name": "access"}]})
    arch["local"].extend(
        {"name": name, "class": "SRAM", "attributes": sram["query"]}
        for name, sram in srams.items()
    )
    fixture_path = output / "representative-queries.yaml"
    fixture_path.write_text(yaml.safe_dump(fixture, sort_keys=False), encoding="utf-8")
    report = evaluate_fixture(fixture_path, output, include_shifter_table=True)
    records = report.pop("records")
    operating_point = audit["operating_point"]
    target_period_ns = 1e9 / operating_point["clock_hz"]
    arithmetic, links = source_links(records, srams, target_period_ns)
    digital = {}
    for row in records:
        component, action = row["component"], row["action"]
        if component in srams:
            srams[component][action] = row
        else:
            digital[component] = row
    vector = vector_source_estimates(digital)
    links.update(vector_source_links(audit, vector, target_period_ns))
    register_transfers, transfer_links = register_transfer_models(audit, digital["register"])
    links.update(transfer_links)
    ascend_routes, ascend_links = ascend_sram_route_model(srams["ascend_ub"])
    links.update(ascend_links)
    write_json(output / "source-estimates.json", {
        **report,
        "digital_query_conditions": {
            "process_nm": digital["multiplier"]["query"]["technology"],
            "latency_ns": digital["multiplier"]["table_latency_ns"],
            "supply_voltage_v": None,
        },
        "digital_primitives": digital,
        "digital_mac_arithmetic": arithmetic,
        "vector_operations": vector,
        **register_transfers,
        "vector_model": {
            "scope": "Shared scalar datapath energy proxy for the four Vector/VXM paths.",
            "timing_sources": [
                "configs/hardware/tsp.json", "configs/execution/vector.json",
                "configs/execution/blocks.json",
            ],
            "steps": VECTOR_STEPS,
            "register_policy": "Materialize each modeled primitive result and read operands "
                               "from datapath-local registers. Binary arithmetic uses two reads "
                               "and one write; fixed-constant bit/seed stages use one read and "
                               "one write. Pipeline-internal activity belongs to the primitive.",
            "fp32_sub": "Use the FP32 adder estimate for subtraction.",
            "fp32_max": "Use one FP32 ADD including its local register accesses "
                        "as the energy proxy for compare and select.",
            "inter_superlane_reduction": "CIM-TSP reuses VXM INT32 ADD including local register "
                                         "accesses. TSP adds the same register accesses to its "
                                         "existing digital MAC arithmetic budget.",
            "boundary_to_fp32": "Use one FP32 ADD as the mixed-source conversion proxy.",
            "boundary_to_int8": "Use one FP32 MUL for scale, the EXP rounding proxy, "
                                "and two FP32 MAX proxies for the lower and upper bounds.",
            "round_to_int": "Proxy an FP32-to-integer rounding step with one integer add, "
                            "one shift and one 32-bit mask.",
            "scale_exponent": "Proxy power-of-two scaling with one integer exponent add "
                              "and one 32-bit bitwise operation.",
            "reciprocal_seed": "Use one integer subtract with a constant as a binary32 "
                               "bit-seed energy proxy for positive normal inputs.",
            "limitations": "The recipes estimate energy for the existing abstract operations. "
                           "Precision, special-value handling and target datapath timing are "
                           "unverified. SRAM and links are billed separately.",
        },
        "sram_query_conditions": {
            "process_nm": CACTI_NODE_NM, "supply_voltage_v": 0.8, "temperature_k": 300,
            "device_flavor": "itrs-lstp", "voltage_source": "cacti/tech_params/22nm.dat",
            "assumption": "One shared read/write port per bank. Full-width access.",
        },
        "sram": srams,
        "ascend_sram_routes": ascend_routes,
        "hbm2_access": HBM2_PRIOR,
        "cim_array_mac_reference": CIM_ARRAY_MAC_REFERENCE,
        "cim_system_cross_check": {
            "source": "https://github.com/pku-pacific-lab-team/LPU-HUAWEI-2012/blob/"
                      "13a69e1d85785c55f7140283584cafcb12580928/docs/public/"
                      "dfp_system_evaluation_20261111.md#L188",
            "process_nm": 7, "supply_voltage_v": None, "clock_hz": None,
            "assumed_tops_per_w": 36, "ops_per_mac": 2, "energy_pj_per_mac": 2 / 36,
            "boundary": "Includes the weight array dynamic energy during compute. "
                        "Readout and weight programming coverage are unspecified.",
        },
    })
    rules = scaling_rules(digital["multiplier"]["query"]["technology"], operating_point)
    count, available = write_target_drafts(output, audit, links, rules, digital)
    if args.freeze_profiles is not None:
        if not count == available == len(audit["coefficient_requirements"]):
            raise ValueError("Cannot freeze a table with missing or unavailable coefficients")
        destination = args.freeze_profiles.resolve()
        if destination == output:
            raise ValueError("Use separate directories for estimator outputs and frozen profiles")
        destination.mkdir(parents=True, exist_ok=True)
        for architecture in ("ascend", "tpu", "tsp", "tsp_cim"):
            copyfile(output / f"{architecture}.draft-profile.json", destination / f"{architecture}.json")
        for name in ("target-conversions.json", "source-estimates.json"):
            copyfile(output / name, destination / name)
    ert_count = sum("ert_energy_pj_per_access" in row for row in records)
    print(f"Verified {ert_count} ERT entries and read the Aladdin shifter table. Wrote {count} conversions "
          f"and {available} usable draft coefficients in {output}")


if __name__ == "__main__":
    main()
