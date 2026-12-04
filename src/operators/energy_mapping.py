"""Translate native action counts to disjoint energy coefficient keys."""

ACTION_FIELDS = ("component", "name", "category", "dtype", "unit", "basis", "role")
SELECTORS = {"architecture", "native_action", "attributes", *ACTION_FIELDS}
TRACE_ATTRIBUTES = {"native_action", "block_node", "parent_node", "repetitions",
                    "child.parent_node", "child.repetitions"}
UNIT_CONVERSIONS = {("byte", "bit"): 8, ("add", "op"): 1}


def action_selector(architecture, action_id, action):
    attributes = action.get("attributes", {})
    return {
        "architecture": architecture,
        "native_action": attributes.get("native_action", action_id),
        **{field: action[field] for field in ACTION_FIELDS},
        "attributes": {key: value for key, value in attributes.items() if key not in TRACE_ATTRIBUTES},
    }


def match_action(row, rules):
    defaults = {"role": "action", "attributes": {}}
    candidates = []
    for rule in rules:
        if all(row[field] in expected if isinstance(expected, list) else row[field] == expected
               for field, expected in {**defaults, **rule["match"]}.items()):
            candidates.append(rule)
    if len(candidates) != 1:
        key = {field: row[field] for field in sorted(SELECTORS)}
        raise ValueError(f"Expected one mapping, found {len(candidates)} for {key}")
    return candidates[0]


def coefficient_target(row, target):
    count_unit = target.get("count_unit", row["unit"])
    factor = 1 if count_unit == row["unit"] else UNIT_CONVERSIONS.get((row["unit"], count_unit))
    if factor is None:
        raise ValueError(f"Unsupported conversion: {row['unit']} -> {count_unit}")
    attributes = dict(target.get("attributes", {}))
    if "route_from" in target:
        route_field = target["route_from"]
        if route_field != "native_action" or "route" in attributes:
            raise ValueError("Expected an unambiguous native stream route")
        attributes["route"] = row[route_field]
    coefficient = {
        "architecture": row["architecture"],
        "component": target.get("component", row["component"]),
        "action": target.get("action", row["name"]),
        "attributes": attributes,
    }
    return coefficient, count_unit, factor
