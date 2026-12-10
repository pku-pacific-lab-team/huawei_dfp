"""Scale the literature Macro density for the report table."""
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def report_estimate(hw, conditions, *, reference=None):
    ref = reference if reference is not None else json.loads((ROOT / "deliverables/phase2/macro-area-reference.json").read_bytes())
    for key in ("clock_hz", "process_nm", "activation_bits", "weight_bits"):
        if type(ref.get(key)) is not int or ref[key] <= 0:
            raise ValueError(f"Invalid Macro reference {key}")
    density = ref.get("tops_per_mm2")
    if type(density) not in (float, int) or not isfinite(density) or density <= 0:
        raise ValueError("Invalid reference density")
    for key in ("measurement_source", "normalization_source"):
        if not isinstance(ref.get(key), str) or not ref[key].strip():
            raise ValueError(f"Missing Macro reference {key}")
    if hw.clock_freq_ghz is None:
        raise ValueError("Macro reference scaling requires the configured clock")
    clock_hz = hw.clock_freq_ghz * 1e9
    a, w = hw.macro_spec.values["activation_bits"], hw.macro_spec.values["weight_bits"]
    normalized = ref["tops_per_mm2"] * (ref["activation_bits"] * ref["weight_bits"]) / (a * w)
    ae = {
        "scope": "macro", "status": "literature_estimate", "unit": "TOPS/mm²",
        "reference": ref, "target_clock_hz": clock_hz,
        "target_activation_bits": a, "target_weight_bits": w,
        "at_reference_clock_tops_per_mm2": normalized,
        "tops_per_mm2": normalized * (clock_hz / ref["clock_hz"]),
        "formula": "reference AE * reference bit product / target bit product * target clock / reference clock",
    }

    if (ae["reference"]["process_nm"], ae["target_clock_hz"]) != (conditions["process_nm"], conditions["clock_hz"]):
        raise ValueError("Macro AE and report must use the same process and target clock")
    return ae
