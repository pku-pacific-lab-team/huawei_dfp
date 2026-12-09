"""Account for the modeled dynamic energy of an executed Decode request."""

from collections import Counter
import json
from math import fsum, isfinite
from pathlib import Path

from ..operators.actions import BASES
from ..operators.energy_mapping import ACTION_FIELDS, action_selector, coefficient_target, match_action


ROOT = Path(__file__).resolve().parents[2]
ENERGY_CONFIG = ROOT / "configs" / "energy"
PROFILE_DIR = ENERGY_CONFIG / "profiles"
STATIC_POWER_PROFILE = ENERGY_CONFIG / "static_power.json"
BOUNDARY_CATEGORIES = {
    "digital_mac": "compute", "vector_op": "compute", "conversion": "compute",
    "sram": "on_chip_storage", "ascend_route": "on_chip_storage", "weight_install": "on_chip_storage",
    "mxm_psum_registers": "on_chip_storage",
    "hbm": "off_chip_storage", "stream": "on_chip_interconnect",
    "cim_mac": "cim", "cim_readout": "cim", "cim_program": "cim",
    "cim_activation_capture": "on_chip_storage", "cim_context_switch": "cim",
}


def profile_bindings(chip, step):
    """Count local profile executions for one chip and one Decode step."""
    if "runs" in step:
        return Counter(step["runs"].values())
    start, stop = chip["layers"]
    bindings = Counter({step["block"]: stop - start})
    bindings.update(step[slot] for slot in ("embedding", "head") if slot in step)
    return bindings


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_static_power(architecture, path=None):
    """Load on-chip leakage and system static background power per chip."""
    profile_path = STATIC_POWER_PROFILE if path is None else Path(path)
    data = _read_json(profile_path)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Incompatible static power profile: {profile_path}")
    arch_table = data.get("architectures")
    if not isinstance(arch_table, dict) or architecture not in arch_table:
        raise ValueError(f"Missing static power entry for architecture {architecture}: {profile_path}")
    entry = arch_table[architecture]
    for key in ("onchip_leakage_w_per_chip", "system_background_w_per_chip", "total_static_w_per_chip"):
        val = entry.get(key)
        if type(val) not in (int, float) or not isfinite(val) or val < 0:
            raise ValueError(f"Invalid static power value {key} for {architecture}: {profile_path}")
    rel = profile_path.relative_to(ROOT).as_posix() if profile_path.is_relative_to(ROOT) else str(profile_path)
    return dict(profile=rel, operating_point=data.get("operating_point"), **entry)


def _key(row):
    return row["component"], row["action"], tuple(sorted(row["attributes"].items()))


def _load_coefficients(path, architecture, mapping):
    profile = _read_json(path)
    expected = {"schema_version": 1, "architecture": architecture,
                "operating_point": mapping["operating_point"], "accounting_policy": mapping["accounting_policy"]}
    if not isinstance(profile, dict) or any(profile.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible energy coefficient profile: {path}")
    source_family = profile.get("primary_source_family")
    if not isinstance(source_family, str) or not source_family:
        raise ValueError(f"Missing energy coefficient source family: {path}")
    rows = profile.get("coefficients")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty coefficient table: {path}")
    coefficients = {}
    units = {"pJ/MAC", "pJ/op", "pJ/element", "pJ/byte", "pJ/bit", "pJ/switch"}
    origins = {"placeholder", "estimator_backed", "literature_proxy", "project_reference", "silicon_calibrated"}
    source_exceptions = {
        ("literature_proxy", "hbm", "hbm", "read", "pJ/bit"),
        ("literature_proxy", "hbm", "hbm", "write", "pJ/bit"),
        ("project_reference", "cim_mac", "macro", "int8_mac", "pJ/MAC"),
    }
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected an energy coefficient object: {path}")
        attrs, bases = row.get("attributes"), row.get("input_bases")
        if (not all(isinstance(row.get(k), str) and row[k] for k in ("component", "action", "unit", "boundary"))
                or not isinstance(attrs, dict) or not all(k and isinstance(v, str) and v for k, v in attrs.items())
                or not isinstance(bases, list) or not bases or not all(isinstance(b, str) and b in BASES for b in bases)
                or len(bases) != len(set(bases)) or row["unit"] not in units
                or row["boundary"] not in BOUNDARY_CATEGORIES):
            raise ValueError(f"Invalid energy coefficient key, unit, basis or boundary: {row}")
        key = _key(row)
        if key in coefficients:
            raise ValueError(f"Duplicate energy coefficient: {key}")
        value = row.get("value")
        if row.get("status") == "unavailable":
            if "value" not in row or value is not None or not isinstance(row.get("reason"), str) or not row["reason"]:
                raise ValueError(f"Invalid unavailable energy coefficient: {key}")
        else:
            origin, evidence, ref = (row.get(k) for k in ("origin", "target_evidence", "derivation_ref"))
            if (row.get("status") != "available" or type(value) not in (int, float)
                    or not isfinite(value) or value < 0 or not isinstance(origin, str) or origin not in origins
                    or evidence not in ("scaled_estimate", "source_operating_point", "placeholder")
                    or (origin == "placeholder") != (evidence == "placeholder")
                    or not isinstance(ref, str) or not ref):
                raise ValueError(f"Invalid energy coefficient value or provenance: {key}")
            source = (origin, row["boundary"], row["component"], row["action"], row["unit"])
            if evidence == "source_operating_point" and source not in source_exceptions:
                raise ValueError(f"Unsupported source operating point exception: {key}")
        coefficients[key] = row
    return profile, coefficients


def load_energy_profile(architecture, *, profile_path=None):
    mapping = _read_json(ENERGY_CONFIG / "action_mapping.json")
    path = Path(profile_path).resolve() if profile_path is not None else PROFILE_DIR / f"{architecture}.json"
    profile, coefficients = _load_coefficients(path, architecture, mapping)
    return path, mapping, profile, coefficients


def _charge(source, missing_count, mapping, coefficients):
    row = dict(source, status="unavailable")
    try:
        rule = match_action(source, mapping["rules"])
    except ValueError as exc:
        return dict(row, reason=str(exc))
    disposition = rule.get("disposition", "mapped")
    if disposition == "diagnostic":
        return None
    row["boundary"] = rule["boundary"]
    if disposition == "unavailable":
        return dict(row, reason=rule["reason"])
    key, unit, factor = coefficient_target(source, rule["target"])
    row.update(coefficient_key=key, count_unit=unit, count_multiplier=factor)
    coefficient = coefficients.get(_key(key))
    if missing_count:
        return dict(row, reason="Action count is unavailable.")
    if coefficient is None:
        return dict(row, reason="Required energy coefficient is missing.")
    if coefficient["status"] == "unavailable":
        return dict(row, reason=coefficient["reason"])
    if (coefficient["unit"] != f"pJ/{unit}" or source["basis"] not in coefficient["input_bases"]
            or coefficient["boundary"] != row["boundary"]):
        return dict(row, reason="Energy coefficient unit, count basis or boundary does not match the mapping.")
    if coefficient["origin"] == "placeholder":
        return dict(row, reason="Energy coefficient is a placeholder.")
    return dict(row, status="available", coefficient_pj=coefficient["value"],
                origin=coefficient["origin"], target_evidence=coefficient["target_evidence"],
                derivation_ref=coefficient["derivation_ref"])


def _action_energy(row, count):
    return count * row["count_multiplier"] * row["coefficient_pj"]


def _subtotal(energies):
    total = fsum(row["modeled_dynamic_energy_pj"] for row in energies)
    status = "partial" if any(row["status"] == "partial" for row in energies) else "available"
    return dict(modeled_dynamic_energy_pj=total, status=status)


def _count_subtotal(counts, available):
    total = fsum(_action_energy(available[key], count) for key, count in counts.items() if key in available)
    status = "partial" if counts.keys() - available.keys() else "available"
    return dict(modeled_dynamic_energy_pj=total, status=status)


def summarize_decode_energy(report, clock_hz, *, profile_path=None):
    architecture = report["architecture"]
    path, mapping, profile, coefficients = load_energy_profile(architecture, profile_path=profile_path)
    charges, profile_counts, profile_operators = {}, {}, {}
    for ref, execution in report["profiles"].items():
        operators = profile_operators[ref] = {}
        for node in execution["nodes"]:
            counts = operators.setdefault(node.get("operator_group", "other"), Counter())
            for action_id, action in node["action_counts"].items():
                count = action["count"]
                if count == 0 or action["role"] != "action":
                    continue
                source = action_selector(architecture, action_id, action)
                missing_count = count is None
                key = (source["native_action"], *(source[field] for field in ACTION_FIELDS),
                       tuple(sorted(source["attributes"].items())), missing_count)
                if key not in charges:
                    charges[key] = _charge(source, missing_count, mapping, coefficients)
                if charges[key] is not None:
                    counts[key] += 1 if missing_count else count
        merged = profile_counts[ref] = Counter()
        for counts in operators.values():
            merged.update(counts)

    available = {key: row for key, row in charges.items() if row is not None and row["status"] == "available"}
    profile_totals = {ref: _count_subtotal(counts, available) for ref, counts in profile_counts.items()}
    references = Counter()
    by_chip = []
    request = report["request"]
    chip_steps = [[] for _ in range(request["decode_steps"])]
    for chip in report["chips"]:
        steps = []
        for index, step in enumerate(chip["steps"]):
            bindings = profile_bindings(chip, step)
            references.update(bindings)
            totals = [dict(profile_totals[ref],
                           modeled_dynamic_energy_pj=n * profile_totals[ref]["modeled_dynamic_energy_pj"])
                      for ref, n in bindings.items() if n]
            steps.append(dict(step=index, **_subtotal(totals)))
            chip_steps[index].append(steps[-1])
        by_chip.append(dict(chip_id=chip["chip_id"], steps=steps, **_subtotal(steps)))
    by_step = [dict(step=index, **_subtotal(steps)) for index, steps in enumerate(chip_steps)]

    action_totals = Counter()
    operator_counts = {}
    for ref, n in references.items():
        if n:
            action_totals.update({key: n * count for key, count in profile_counts[ref].items()})
            for group, counts in profile_operators[ref].items():
                operator_counts.setdefault(group, Counter()).update({key: n * count for key, count in counts.items()})
    by_action, unavailable = [], []
    by_boundary = Counter()
    for key, count in sorted(action_totals.items()):
        row = charges[key]
        source_count = None if key[-1] else count
        if key in available:
            energy = _action_energy(row, count)
            by_boundary[row["boundary"]] += energy
            by_action.append(dict(row, source_count=count, billed_count=count * row["count_multiplier"],
                                  energy_pj=energy))
        else:
            missing = {"unavailable_count_occurrences": count} if source_count is None else {}
            unavailable.append(dict(row, source_count=source_count, **missing))
    by_category = Counter()
    for boundary, value in by_boundary.items():
        by_category[BOUNDARY_CATEGORIES[boundary]] += value
    total = fsum(row["energy_pj"] for row in by_action)
    cycles = report.get("critical_path_cycles")
    power = None
    seconds = None
    if report["mode"] == "timing" and cycles and cycles > 0 and clock_hz and isfinite(clock_hz) and clock_hz > 0:
        seconds = cycles / clock_hz
        power = dict(watts=total * 1e-12 / seconds, elapsed_seconds=seconds, elapsed_cycles=cycles,
                     clock_hz=clock_hz, scope="Modeled dynamic energy over the zero-network Decode compute critical path.")
    token_count = request["batch"] * request["decode_steps"]
    static = load_static_power(architecture)
    active_chips = len(report.get("chips", ()))
    leak_w_per_chip = static["onchip_leakage_w_per_chip"]
    leak_power_w = active_chips * leak_w_per_chip
    leak_energy_pj = leak_power_w * seconds * 1e12 if seconds is not None else None
    total_chip_energy_pj = total + leak_energy_pj if leak_energy_pj is not None else None
    onchip_leakage = dict(
        status="available" if leak_energy_pj is not None else "unavailable_without_timing",
        profile=static["profile"],
        operating_point=static["operating_point"],
        active_chips=active_chips,
        onchip_leakage_w_per_chip=leak_w_per_chip,
        onchip_leakage_power_w=leak_power_w,
        breakdown_w_per_chip=static["onchip_leakage_breakdown_w"],
        elapsed_seconds=seconds,
        modeled_onchip_leakage_energy_pj=leak_energy_pj,
        modeled_onchip_leakage_energy_pj_per_token=leak_energy_pj / token_count if leak_energy_pj is not None else None,
    )
    return dict(
        schema_version=1,
        status="partial" if unavailable else "available",
        scope="Modeled dynamic subtotal plus on-chip static leakage (when timed) across placed chips and Decode steps.",
        profile=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        coefficient_operating_point=profile["operating_point"],
        primary_source_family=profile["primary_source_family"],
        accounting_policy=profile["accounting_policy"],
        modeled_dynamic_energy_pj=total,
        modeled_dynamic_energy_pj_per_token=total / token_count,
        modeled_total_chip_energy_pj=total_chip_energy_pj,
        modeled_total_chip_energy_pj_per_token=total_chip_energy_pj / token_count if total_chip_energy_pj is not None else None,
        onchip_leakage=onchip_leakage,
        token_count=token_count,
        average_modeled_dynamic_power=power,
        by_category_pj=dict(by_category),
        by_boundary_pj=dict(by_boundary),
        by_action=by_action,
        by_chip=by_chip,
        by_step=by_step,
        by_operator={group: _count_subtotal(counts, available) for group, counts in operator_counts.items()},
        unavailable_actions=unavailable,
        coverage_gaps=mapping["coverage_gaps"],
    )


def attach_decode_energy(report, clock_hz, *, profile_path=None):
    energy = summarize_decode_energy(report, clock_hz, profile_path=profile_path)
    by_operator = energy.pop("by_operator")
    path = report.get("critical_path")
    path_cycles = Counter()
    for entry in path or ():
        path_cycles[entry["operator_group"]] += entry["cycles"]
    total_cycles = report.get("critical_path_cycles")
    total_energy = energy["modeled_dynamic_energy_pj"]
    breakdown = {}
    for group, subtotal in sorted(by_operator.items()):
        cycles = path_cycles[group] if path is not None else None
        energy_pj = subtotal["modeled_dynamic_energy_pj"]
        breakdown[group] = dict(
            critical_path_cycles=cycles,
            critical_path_seconds=cycles / clock_hz if cycles is not None and clock_hz else None,
            latency_fraction=cycles / total_cycles if total_cycles else None,
            modeled_dynamic_energy_pj=energy_pj,
            energy_fraction=energy_pj / total_energy if total_energy else None,
            energy_status=subtotal["status"],
        )
    report["energy"] = energy
    report["by_operator"] = breakdown
