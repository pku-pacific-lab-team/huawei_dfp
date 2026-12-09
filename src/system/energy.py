"""Price the baseline physical communication ledger and combine it with chip energy."""

from collections import Counter, defaultdict
import json
from math import fsum, isfinite

from ..models.energy import ENERGY_CONFIG, ROOT, load_energy_profile, load_static_power


LINK_PROFILE = ENERGY_CONFIG / "interconnect.json"


def load_link_coefficients(path):
    profile = json.loads(path.read_bytes())
    rows = profile.get("coefficients") if isinstance(profile, dict) else None
    if not isinstance(rows, list) or not rows or profile.get("schema_version") != 1:
        raise ValueError(f"Incompatible interconnect energy profile: {path}")
    coefficients = {}
    for row in rows:
        value = row.get("value")
        if (row.get("unit") != "pJ/bit" or row.get("count_multiplier") != 8
                or type(value) not in (int, float) or not isfinite(value) or value < 0
                or not row.get("source") or not row.get("applies_to")):
            raise ValueError(f"Invalid interconnect energy coefficient: {row}")
        for entry in row["applies_to"]:
            arch, medium = key = entry["architecture"], entry["medium"]
            basis = "frame_byte_hops" if arch in ("tsp", "tsp_cim") else "payload_byte_hops"
            if row.get("count_basis") != basis or key in coefficients:
                raise ValueError(f"Wrong count basis or duplicate interconnect energy coefficient: {key}")
            coefficients[key] = {k: v for k, v in row.items() if k != "applies_to"} | {"scope": entry["scope"]}
    return coefficients


class LinkTraffic:
    def __init__(self, fabric, rank_map):
        self.rank_map = rank_map
        self.tsp_frames = fabric.family == "tsp"
        self.by_medium = defaultdict(lambda: defaultdict(Counter))
        self.tpu_exclusions = {}
        self.slots_per_leaf = None
        layout = fabric.config["layout"]
        if fabric.family == "tpu":
            cube = layout["cube"]
            for cable, (a, b, _, _, _) in enumerate(fabric.links):
                # Cables are built in the positive direction, including the wrap.
                coords = zip(fabric.coords(a), fabric.coords(b), cube)
                if any(y < x or x // width != y // width for x, y, width in coords):
                    self.tpu_exclusions[cable] = "TPU ICI wrap or cross-cube edge"
        elif fabric.family == "ascend":
            self.slots_per_leaf = layout["server_size"] * layout["servers_per_leaf"]

    def record(self, row):
        if row.get("action") != "hop":
            return
        medium = row["medium"]
        reason = None
        if medium == "ici":
            reason = self.tpu_exclusions.get(row["link"] // 2)
        elif medium == "roce":
            start, end = (self.rank_map[row[k]] // self.slots_per_leaf for k in ("src_rank", "dst_rank"))
            if start != end:
                reason = "Ascend RoCE path traverses multiple leaves"
        counts = self.by_medium[medium][reason]
        counts["payload_byte_hops"] += row["bytes"]
        if self.tsp_frames:
            counts["frame_byte_hops"] += row["frame_bytes"]


def _subtotal(parts):
    return dict(modeled_energy_joules=fsum(part["modeled_energy_joules"] or 0 for part in parts.values()),
                status="partial" if any(part["status"] != "available" for part in parts.values()) else "available")


def _link_energy(architecture, traffic):
    coefficients = load_link_coefficients(LINK_PROFILE)
    by_medium = {}
    for medium, by_scope in sorted(traffic.by_medium.items()):
        coefficient = coefficients.get((architecture, medium))
        totals = Counter()
        unavailable = []
        billed_bits, energy = 0, 0.
        for reason, counts in by_scope.items():
            totals.update(counts)
            if reason or coefficient is None:
                unavailable.append(dict(reason=reason or "Missing link energy coefficient", **counts))
            else:
                billed_bits = counts[coefficient["count_basis"]] * coefficient["count_multiplier"]
                energy = billed_bits * coefficient["value"] * 1e-12
        by_medium[medium] = dict(**totals, billed_bits=billed_bits, coefficient=coefficient,
                                 modeled_energy_joules=energy, unavailable_traffic=unavailable,
                                 status="partial" if unavailable else "available")
    return dict(**_subtotal(by_medium), by_medium=by_medium, profile=LINK_PROFILE.relative_to(ROOT).as_posix())


def _storage_and_reduction_energy(architecture, counts, storage_level):
    path, _, profile, coefficients = load_energy_profile(architecture)
    storage = {"HBM": "hbm", "MEM": "mem"}[storage_level]
    vector = "vxm" if storage == "mem" else "vector"
    actions = {
        "endpoint": {"endpoint_read_bytes": (storage, "read"), "endpoint_write_bytes": (storage, "write")},
        "forwarding": {"transit_sram_read_bytes": (storage, "read"), "transit_sram_write_bytes": (storage, "write")},
        "reduction": {"reduction_read_bytes": (storage, "read"), "reduction_write_bytes": (storage, "write"),
                      "int32_adds": (vector, "int32_add")},
    }
    breakdown = {}
    for group, fields in actions.items():
        by_action = {}
        for name, (component, action) in fields.items():
            if name not in counts:
                continue
            count = counts[name]
            coefficient = coefficients.get((component, action, ()))
            unit = "op" if action == "int32_add" else "bit" if component == "hbm" else "byte"
            multiplier = 8 if unit == "bit" else 1
            available = (coefficient is not None and coefficient["status"] == "available"
                         and coefficient["origin"] != "placeholder" and coefficient["unit"] == f"pJ/{unit}"
                         and "logical" in coefficient["input_bases"])
            energy = count * multiplier * coefficient["value"] * 1e-12 if available else None
            by_action[name] = dict(count=count, count_multiplier=multiplier, coefficient=coefficient,
                                   modeled_energy_joules=energy if count else 0.,
                                   status="available" if available or not count else "unavailable")
            if count and not available:
                by_action[name]["reason"] = "Missing or incompatible energy coefficient"
        breakdown[group] = dict(**_subtotal(by_action), by_action=by_action)
    return breakdown, dict(profile=path.relative_to(ROOT).as_posix(), operating_point=profile["operating_point"],
                           storage_level=storage_level, storage_count_basis="valid payload bytes",
                           storage_policy="Use resident storage as the proxy for endpoint and reduction memory. "
                                          "TSP forwarding uses one MEM write and read per intermediate hop.")


def summarize_system_energy(report, counts, traffic, storage_level, elapsed_ns, *, active_chips=None):
    architecture = report["architecture"]
    parts, endpoint_profile = _storage_and_reduction_energy(architecture, counts, storage_level)
    parts["links"] = _link_energy(architecture, traffic)
    communication = dict(**_subtotal(parts), **parts, endpoint_profile=endpoint_profile)
    saved = report.get("energy") or {}
    chip_pj = saved.get("modeled_dynamic_energy_pj")
    if type(chip_pj) in (int, float) and isfinite(chip_pj) and chip_pj >= 0 and saved.get("status") in (
            "available", "partial"):
        chip = dict(modeled_energy_joules=chip_pj * 1e-12, status=saved["status"], profile=saved.get("profile"),
                    unavailable_action_count=len(saved.get("unavailable_actions", ())))
    else:
        chip = dict(modeled_energy_joules=None, status="unavailable",
                    reason="No usable chip energy subtotal in the paired computation report")
    summary = _subtotal({"chip": chip, "communication": communication})
    dynamic_total = summary["modeled_energy_joules"]
    tokens = report["request"]["batch"] * report["request"]["decode_steps"]
    elapsed_seconds = elapsed_ns * 1e-9 if elapsed_ns is not None else None
    n_chips = len(report.get("chips", ())) if active_chips is None else active_chips
    static_cfg = load_static_power(architecture)
    leak_w_per_chip = static_cfg["onchip_leakage_w_per_chip"]
    bg_w_per_chip = static_cfg["system_background_w_per_chip"]
    total_static_w_per_chip = static_cfg["total_static_w_per_chip"]
    if elapsed_seconds is not None and n_chips > 0:
        leak_power_w = n_chips * leak_w_per_chip
        bg_power_w = n_chips * bg_w_per_chip
        total_static_power_w = leak_power_w + bg_power_w
        leak_j = leak_power_w * elapsed_seconds
        bg_j = bg_power_w * elapsed_seconds
        static_j = total_static_power_w * elapsed_seconds
        static_status = "available"
    else:
        leak_power_w = n_chips * leak_w_per_chip
        bg_power_w = n_chips * bg_w_per_chip
        total_static_power_w = leak_power_w + bg_power_w
        leak_j = bg_j = static_j = 0.0
        static_status = "not_applicable" if n_chips == 0 else "unavailable_without_timing"
    dynamic_plus_leakage = dynamic_total + leak_j
    total = dynamic_total + static_j
    static_block = dict(
        status=static_status,
        profile=static_cfg["profile"],
        operating_point=static_cfg["operating_point"],
        active_chips=n_chips,
        onchip_leakage_w_per_chip=leak_w_per_chip,
        system_background_w_per_chip=bg_w_per_chip,
        total_static_w_per_chip=total_static_w_per_chip,
        onchip_leakage_power_w=leak_power_w,
        system_background_power_w=bg_power_w,
        total_static_power_w=total_static_power_w,
        onchip_leakage_joules=leak_j,
        system_background_joules=bg_j,
        total_static_joules=static_j,
        onchip_leakage_breakdown_w_per_chip=static_cfg["onchip_leakage_breakdown_w"],
        system_background_basis=static_cfg["system_background_basis"],
    )
    step_totals = report.get("step_totals") or ()
    useful_ops = 2 * sum(st.get("logical_useful_macs", 0) for st in step_totals) if step_totals else None
    def _tops_w(energy_j):
        return (useful_ops * 1e-12) / energy_j if useful_ops and energy_j and energy_j > 0 else None
    energy_efficiency = dict(
        logical_useful_ops=useful_ops,
        dynamic_tops_per_w=_tops_w(dynamic_total),
        dynamic_plus_leakage_tops_per_w=_tops_w(dynamic_plus_leakage),
        total_tops_per_w=_tops_w(total),
        tokens_per_joule_dynamic=tokens / dynamic_total if dynamic_total > 0 else None,
        tokens_per_joule_dynamic_plus_leakage=tokens / dynamic_plus_leakage if dynamic_plus_leakage > 0 else None,
        tokens_per_joule_total=tokens / total if total > 0 else None,
    )
    return dict(
        schema_version=1,
        scope="Baseline routing and timing in this system replay (dynamic + on-chip leakage + system static background)",
        modeled_energy_joules=total,
        status=summary["status"],
        chip=chip,
        communication=communication,
        static=static_block,
        dynamic_energy_joules=dynamic_total,
        dynamic_energy_joules_per_token=dynamic_total / tokens,
        dynamic_plus_leakage_joules=dynamic_plus_leakage,
        dynamic_plus_leakage_joules_per_token=dynamic_plus_leakage / tokens,
        token_count=tokens,
        elapsed_seconds=elapsed_seconds,
        modeled_energy_joules_per_token=total / tokens,
        average_dynamic_power_w=dynamic_total / elapsed_seconds if elapsed_seconds else None,
        average_dynamic_plus_leakage_power_w=dynamic_plus_leakage / elapsed_seconds if elapsed_seconds else None,
        average_modeled_power_w=total / elapsed_seconds if elapsed_seconds else None,
        energy_efficiency=energy_efficiency,
    )
