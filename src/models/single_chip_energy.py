"""Single-chip SwiGLU FFN energy and efficiency benchmark across the four architectures."""

from copy import copy, deepcopy
from dataclasses import asdict, replace

from ..core.tsp_cim.hemisphere import CIMWeightResidency
from .block_graph import widths
from .configuration import model_configuration
from .decoder_kernels import DecoderKernels
from .energy import attach_decode_energy
from .llama_block import RankOperators


FFN_PRESETS = {
    "llama3_8b_ffn": {
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "rms_norm_eps": 1e-5,
        "description": "LLaMA3-8B single-layer SwiGLU FFN (168 MiB INT8 weights)",
    },
    "deepseek_r1_expert_ffn": {
        "hidden_size": 7168,
        "intermediate_size": 2048,
        "rms_norm_eps": 1e-6,
        "description": "DeepSeek-R1 single expert SwiGLU FFN (42 MiB INT8 weights)",
    },
}


class SingleChipFFN(RankOperators):
    """One full SwiGLU FFN layer mapped across all compute units of a single chip."""

    def __init__(self, kernels, batch, hidden_size, intermediate_size, *,
                 rms_norm_eps=1e-5, include_norm_residual=False):
        super().__init__(kernels, rank=0)
        self.u = kernels.units
        self.b = batch
        self.h = hidden_size
        self.i = intermediate_size
        self.epsilon = rms_norm_eps
        self.include_norm_residual = include_norm_residual

    def build(self):
        hidden = self.tensor("input", (self.b, self.h), "INT8", widths(self.b * self.h, self.u), "input")
        ffn_input = self.rms("ffn_norm", hidden) if self.include_norm_residual else hidden
        with self.in_operator_group("ffn"):
            gate = self.matrix("ffn.gate", ffn_input, self.i)
            up = self.matrix("ffn.up", ffn_input, self.i)
            act = self.element("ffn.swiglu", [gate, up], "INT8", "swiglu")
            down = self.matrix("ffn.down", act, self.h)
            down_int8 = self.cast("ffn.down.to_int8", down, "INT8")
        if self.include_norm_residual:
            self.element("output", [hidden, down_int8], "INT8", "residual")
        return self


def _apply_cim_residency(base_graph, weight_residency):
    graph = copy(base_graph)
    graph.nodes = deepcopy(base_graph.nodes)
    if weight_residency is None:
        return graph
    transient = CIMWeightResidency(reserved=weight_residency.reserved)
    graph.program = []
    for node, phases in zip(graph.nodes, base_graph.program, strict=True):
        residency = weight_residency if node["id"] == "ffn.gate" else transient
        if residency.pinned_per_domain:
            node["weight_residency"] = asdict(residency)
        graph.program.append([
            (label, [replace(call, weight_residency=residency)
                     if call and call.kind == "gemm" else call for call in runs], repeats)
            for label, runs, repeats in phases
        ])
    return graph


def _resolve_dimensions(workload, hidden_size, intermediate_size, rms_norm_eps):
    if workload is not None:
        if workload not in FFN_PRESETS:
            raise ValueError(f"Unknown single-chip FFN preset: {workload}")
        preset = FFN_PRESETS[workload]
        h = preset["hidden_size"] if hidden_size is None else hidden_size
        inter = preset["intermediate_size"] if intermediate_size is None else intermediate_size
        eps = preset["rms_norm_eps"] if rms_norm_eps is None else rms_norm_eps
        name = workload if (hidden_size is None and intermediate_size is None) else f"{workload}_custom"
    else:
        if hidden_size is None or intermediate_size is None:
            raise ValueError("Provide either a preset workload or both hidden_size and intermediate_size")
        h, inter = hidden_size, intermediate_size
        eps = 1e-5 if rms_norm_eps is None else rms_norm_eps
        name = f"custom_ffn_h{h}_i{inter}"
    for label, value in (("hidden_size", h), ("intermediate_size", inter)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    return name, h, inter, eps


def run_single_chip_ffn(
    architecture,
    spec,
    *,
    workload="llama3_8b_ffn",
    hidden_size=None,
    intermediate_size=None,
    rms_norm_eps=None,
    batch=1,
    decode_steps=1,
    mode="timing",
    auto_tile=True,
    include_norm_residual=False,
    energy_profile=None,
    config_dir=None,
):
    """Simulate a single-chip SwiGLU FFN workload and summarize dynamic + on-chip leakage energy."""
    if mode not in ("timing", "count"):
        raise ValueError("mode must be 'timing' or 'count'")
    if auto_tile and mode != "timing":
        raise ValueError("auto_tile requires timing mode")
    for label, value in (("batch", batch), ("decode_steps", decode_steps)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    name, h, inter, eps = _resolve_dimensions(workload, hidden_size, intermediate_size, rms_norm_eps)

    kernels = DecoderKernels(architecture, spec, mode, config_dir=config_dir)
    base_graph = SingleChipFFN(
        kernels, batch, h, inter, rms_norm_eps=eps, include_norm_residual=include_norm_residual
    ).build()

    weight_banks = spec.macro_spec.values["weight_contexts"] if architecture == "tsp_cim" else 2
    pinned = (weight_banks - 2) if (architecture == "tsp_cim" and decode_steps > 1) else 0

    profiles = {}
    step_refs = []
    for step_idx in range(decode_steps):
        if pinned:
            warm = step_idx > 0
            key = "p_warm" if warm else "p_cold"
            residency = CIMWeightResidency(reserved=pinned, pinned_per_domain=pinned, warm=warm)
        else:
            key = "p0"
            residency = None
        if key not in profiles:
            graph = _apply_cim_residency(base_graph, residency)
            profiles[key] = graph.execute(search_tiles=auto_tile)
        step_refs.append(key)

    expected_step_macs = 3 * batch * h * inter
    for ref, prof in profiles.items():
        if prof["useful_macs"] != expected_step_macs:
            raise ValueError(f"Profile {ref} MAC count {prof['useful_macs']} disagrees with {expected_step_macs}")

    steps = []
    step_totals = []
    critical_path = []
    total_cycles = 0 if mode == "timing" else None
    peak_mem = None
    for step_idx, ref in enumerate(step_refs):
        prof = profiles[ref]
        cyc = prof["local_compute_cycles"]
        if mode == "timing":
            total_cycles += cyc
            for node in prof["nodes"]:
                critical_path.append(dict(
                    step=step_idx,
                    node=node["id"],
                    operator_group=node["operator_group"],
                    cycles=node["local_compute_cycles"],
                ))
        steps.append(dict(
            block=ref,
            local_compute_cycles=cyc,
            local_compute_seconds=cyc / kernels.clock if mode == "timing" and kernels.clock else None,
            useful_macs=prof["useful_macs"],
        ))
        step_totals.append(dict(
            step=step_idx,
            logical_useful_macs=expected_step_macs,
            executed_useful_macs=prof["useful_macs"],
        ))
        cur_peak = prof["capacity"]["peak"]
        if peak_mem is None or cur_peak["required_bytes"] > peak_mem["required_bytes"]:
            peak_mem = dict(cur_peak, profile=ref)

    first_cap = next(iter(profiles.values()))["capacity"]
    chip = dict(chip_id=0, layers=[0, 1], steps=steps, peak=peak_mem)
    report = dict(
        schema_version=1,
        kind="single_chip_ffn",
        mode=mode,
        architecture=architecture,
        workload=name,
        dimensions=dict(hidden_size=h, intermediate_size=inter, rms_norm_eps=eps,
                        include_norm_residual=include_norm_residual,
                        logical_weight_bytes=3 * h * inter + (4 * h if include_norm_residual else 0)),
        request=dict(batch=batch, sequence_length=0, decode_steps=decode_steps),
        configuration=model_configuration(kernels),
        resources=kernels.resources,
        auto_tile=auto_tile,
        chips=[chip],
        profiles=profiles,
        step_totals=step_totals,
        critical_path_cycles=total_cycles,
        critical_path_seconds=total_cycles / kernels.clock if total_cycles is not None and kernels.clock else None,
        critical_path=critical_path if mode == "timing" else None,
    )
    attach_decode_energy(report, kernels.clock, profile_path=energy_profile)

    energy = report["energy"]
    leak = energy["onchip_leakage"]
    token_count = batch * decode_steps
    useful_macs = expected_step_macs * decode_steps
    useful_ops = 2 * useful_macs
    elapsed_s = report["critical_path_seconds"]
    dyn_j = energy["modeled_dynamic_energy_pj"] * 1e-12
    leak_j = (leak["modeled_onchip_leakage_energy_pj"] * 1e-12
              if leak["modeled_onchip_leakage_energy_pj"] is not None else None)
    tot_j = (energy["modeled_total_chip_energy_pj"] * 1e-12
             if energy["modeled_total_chip_energy_pj"] is not None else None)
    by_boundary_mj_per_tok = {
        boundary: pj * 1e-9 / token_count
        for boundary, pj in sorted(energy["by_boundary_pj"].items())
    }
    report["summary"] = dict(
        architecture=architecture,
        workload=name,
        hidden_size=h,
        intermediate_size=inter,
        include_norm_residual=include_norm_residual,
        batch=batch,
        decode_steps=decode_steps,
        token_count=token_count,
        auto_tile=auto_tile,
        clock_hz=kernels.clock,
        active_chips=1,
        critical_path_cycles=total_cycles,
        elapsed_us=elapsed_s * 1e6 if elapsed_s is not None else None,
        elapsed_us_per_step=(elapsed_s * 1e6 / decode_steps) if elapsed_s is not None else None,
        tokens_per_second=(token_count / elapsed_s) if elapsed_s else None,
        peak_memory_bytes=peak_mem["required_bytes"],
        capacity_bytes=first_cap["capacity_bytes"],
        peak_memory_utilization=peak_mem["required_bytes"] / first_cap["capacity_bytes"],
        logical_useful_macs=useful_macs,
        logical_useful_ops=useful_ops,
        dynamic_energy_mj=dyn_j * 1e3,
        onchip_leakage_mj=leak_j * 1e3 if leak_j is not None else None,
        total_energy_mj=tot_j * 1e3 if tot_j is not None else None,
        dynamic_energy_mj_per_token=dyn_j * 1e3 / token_count,
        onchip_leakage_mj_per_token=leak_j * 1e3 / token_count if leak_j is not None else None,
        total_energy_mj_per_token=tot_j * 1e3 / token_count if tot_j is not None else None,
        average_dynamic_power_w=(dyn_j / elapsed_s) if elapsed_s else None,
        onchip_leakage_power_w=leak["onchip_leakage_power_w"],
        average_total_power_w=(tot_j / elapsed_s) if (elapsed_s and tot_j is not None) else None,
        effective_tops_per_w_dynamic=(useful_ops * 1e-12 / dyn_j) if dyn_j > 0 else None,
        effective_tops_per_w_total=(useful_ops * 1e-12 / tot_j) if (tot_j and tot_j > 0) else None,
        tokens_per_joule_dynamic=(token_count / dyn_j) if dyn_j > 0 else None,
        tokens_per_joule_total=(token_count / tot_j) if (tot_j and tot_j > 0) else None,
        dynamic_breakdown_mj_per_token=by_boundary_mj_per_tok,
        energy_status=energy["status"],
    )
    return report
