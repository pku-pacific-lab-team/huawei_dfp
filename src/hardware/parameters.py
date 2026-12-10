"""Validate numeric hardware and execution parameters at the configuration boundary."""
import math


FIELDS = {"value", "unit", "scope"}


def read_parameter(raw, name, unit, scope, *, integer=False, zero=False, required=True):
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        raise ValueError(f"{name}: expected {sorted(FIELDS)}")
    if raw["unit"] != unit or raw["scope"] != scope:
        raise ValueError(f"{name}: expected unit={unit}, scope={scope}")
    value = raw["value"]
    # None 只能表示允许缺失的参数；零值只有调用方明确许可时才合法。
    if value is None:
        if required:
            raise ValueError(f"{name}: missing required value")
        return None
    # Python 的 bool 属于 int 子类，必须单独拒绝，避免把 true 当成容量或单元数量。
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: invalid numeric value")
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name}: value must be finite and {'nonnegative' if zero else 'positive'}")
    if integer and type(value) is not int:
        raise ValueError(f"{name}: expected integer")
    return value
