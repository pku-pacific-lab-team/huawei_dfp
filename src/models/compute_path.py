"""Replay one Decode stream with exclusive chip compute and zero-time messages."""

from dataclasses import dataclass
from operator import attrgetter


class LocalDurations:
    def __init__(self, chips, stages, profiles):
        self.operators = {name: {op["id"]: op for op in profile["nodes"]} for name, profile in profiles.items()}
        self.inventory = {chip["chip_id"]: chip for chip in chips}
        self.stages = stages

    def rank_operators(self, node):
        name = node["id"]
        step = int(name.partition("/")[0].split(".")[1])
        ids = node["chips"] if "invocation" in node else self.stages[node["stage"]]["chips"]
        for chip in ids:
            bindings = self.inventory[chip]["steps"][step]
            key = (bindings["runs"][node["invocation"]] if "invocation" in node
                   else bindings[node["profile_slot"]])
            op = self.operators[key].get(node["profile_node"])
            if op is None or op["local_compute_cycles"] is None:
                if node.get("service") == "external_token_selection" and chip != node["owner_chip"]:
                    continue
                raise ValueError(f"Missing timing at {name} on chip {chip}")
            yield chip, key, op

    def ranks(self, node):
        for chip, _, op in self.rank_operators(node):
            yield chip, op["local_compute_cycles"]

@dataclass(slots=True)
class _Completion:
    cycle: int
    previous: "_Completion | None" = None
    node: str | None = None
    chip: int | None = None
    profile: str | None = None
    op: dict | None = None


def _replay(schedule, events, chips, stages, profiles):
    local = LocalDurations(chips, stages, profiles)
    messages = {e["id"]: e for e in events}
    origin = _Completion(0)
    free = dict.fromkeys(local.inventory, origin)
    finished, latest = {}, {}
    cycle = attrgetter("cycle")

    def ready(deps, chip):
        return max((finished[d].get(chip, latest[d]) for d in deps), key=cycle, default=origin)

    for node in schedule:
        name, deps = node["id"], node["depends_on"]
        event = messages.get(name, {})
        times = {}
        if "profile_node" in node:
            for chip, key, op in local.rank_operators(node):
                duration = op["local_compute_cycles"]
                start = max(free[chip], ready(deps, chip), key=cycle)
                times[chip] = start
                if duration:
                    completion = _Completion(start.cycle + duration, start, name, chip, key, op)
                    times[chip] = free[chip] = completion
            if event.get("kind") in ("tp_all_reduce_sum", "tp_all_gather", "tp_gather"):
                end = max(times.values(), key=cycle)
                times = dict.fromkeys(event.get("destinations", times), end)
        elif node.get("operation") == "input" and deps:
            # An externally supplied hidden state starts the next serial Decode step.
            times = dict.fromkeys(node["chips"], max((latest[d] for d in deps), key=cycle))
        elif "deliveries" in event:
            # PP can send different rank replicas independently. Co-located
            # consumers keep the local result without a recorded delivery.
            for chip in node.get("chips", []):
                times[chip] = ready(deps, chip)
            for route in event["deliveries"]:
                times[route["destination"]] = ready(deps, route["source"])
        else:
            ids = node.get("chips", [node.get("owner_chip")])
            times = {chip: ready(deps, chip) for chip in ids}
        finished[name] = times
        latest[name] = max(times.values(), key=cycle)
    return latest[schedule[-1]["id"]]


def compute_path_cycles(schedule, events, chips, stages, profiles):
    return _replay(schedule, events, chips, stages, profiles).cycle


def compute_path_report(schedule, events, chips, stages, profiles, clock_hz):
    end = _replay(schedule, events, chips, stages, profiles)
    cycles = end.cycle
    path = []
    while end.previous is not None:
        path.append(dict(schedule_node=end.node, chip_id=end.chip, profile=end.profile, profile_node=end.op["id"],
                         operator_group=end.op.get("operator_group", "other"), cycles=end.cycle - end.previous.cycle))
        end = end.previous
    return dict(critical_path_cycles=cycles, critical_path_seconds=cycles / clock_hz if clock_hz else None,
                critical_path=path[::-1])


def tile_metrics(chips, profiles, timing):
    private, workspace = {}, 0
    resident = max(chip["resident_bytes"] for chip in chips)
    for profile in profiles.values():
        resident = max(resident, profile["capacity"]["peak"]["required_bytes"])
        for node in profile["nodes"]:
            explicit = sum(sum(profile["tensors"][t]["bytes_per_unit"])
                           for t in node["live_tensors"] if t.endswith(".workspace"))
            workspace = max(workspace, explicit + sum(node["scratch_per_unit"]))
            for level, value in node["private_memory"].items():
                level = level.lower()
                private[level] = max(private.get(level, 0), value["required_bytes"])
    return dict(critical_path_cycles=timing["critical_path_cycles"], critical_path_seconds=timing["critical_path_seconds"],
                peak_chip_resident_bytes=resident, peak_chip_workspace_bytes=workspace,
                peak_private_bytes_per_unit=private)
