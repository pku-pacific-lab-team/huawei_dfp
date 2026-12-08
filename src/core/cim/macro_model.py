"""Analytical Macro actions, separate from transport and cross-Macro reduction.

Counts are physical full-Macro actions (tails are zero padded). They are not
switching activity or measured circuit energy. Task timing belongs to the hemisphere scheduler.
"""
from ...hardware.macro import CIMMacroSpec

# 本文件只负责一个 Macro 的局部动作及权重槽位状态。
# 跨 Macro 的广播、K 归约和系统执行时间由上层另行建模。


def positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class CIMMacroModel:
    def __init__(self, spec: CIMMacroSpec):
        self.spec = spec

    def compute(self, rows, k=16, n=32, *, data_format="INT8"):
        if data_format != "INT8":
            raise ValueError("CIM Macro supports INT8 operands and INT32 results only")
        for name, value in (("rows", rows), ("k", k), ("n", n)):
            positive_integer(value, name)
        spec = self.spec
        if k > spec.block_k_dim or n > spec.block_n_dim:
            raise ValueError("compute shape exceeds one Macro")
        bits = spec.values["activation_bits"]
        # k/n 表示尾块的有效范围；硬件仍发出完整 K16×N32 动作，不默认获得门控收益。
        # bit_serial_cycles 是局部逐位动作数；local_tree_adds 每位每列需合并 K 个贡献。
        counts = {
            "useful_mac": rows * k * n,
            "issued_mac": rows * spec.macs_per_launch,
            "launches": rows,
            "bit_serial_cycles": rows * bits,
            "activation_capture_bytes": rows * spec.block_k_dim,
            "result_bytes": rows * spec.block_n_dim * 4,
            "weight_word_bit_products": rows * spec.macs_per_launch * bits,
            "local_tree_adds": rows * spec.block_n_dim * (spec.block_k_dim - 1) * bits,
            "shift_accumulates": rows * spec.block_n_dim * bits,
        }
        return {"counts": counts, "cycles": None, "energy_pj": None, "area_mm2": None}

    def program_context(self):
        spec = self.spec
        # 编程一套完整权重：512 byte / 每组 32 byte = 16 组 wordline 动作。
        words = spec.context_bytes // spec.values["write_wordline_bytes"]
        return {"counts": {"program_bytes": spec.context_bytes, "program_wordlines": words},
                "cycles": None, "energy_pj": None, "area_mm2": None}

    def switch_context(self):
        return {"counts": {"context_switches": 1}, "cycles": None,
                "energy_pj": None, "area_mm2": None}


class MacroContexts:
    """Tags only, called at drained task boundaries; no cycle/ISA state machine.

    Replacement is round-robin over inactive contexts. Programming an active
    context is forbidden. Numerical SRAM data and in-flight work are not modeled.
    """
    def __init__(self, spec: CIMMacroSpec, *, reserved=0):
        # tags 保存各槽的权重身份，active 指当前选中槽，next_victim 指下次替换起点。
        # 这里只存标签，不保存 SRAM 数值，也不追踪仍在执行中的任务。
        self.tags = [None] * spec.values["weight_contexts"]
        if not 0 <= reserved <= len(self.tags) - 2:
            raise ValueError("Keep two transient CIM contexts for compute and prefetch")
        self.reserved = reserved
        self.active = None
        self.next_victim = reserved

    def _index(self, index):
        if type(index) is not int or not 0 <= index < len(self.tags):
            raise ValueError("invalid context index")

    @staticmethod
    def _tag(tag):
        if tag is None:
            raise ValueError("weight tag cannot be None")
        try:
            hash(tag)
        except TypeError as exc:
            raise ValueError("weight tag must be hashable") from exc

    def load(self, index, tag):
        self._index(index)
        self._tag(tag)
        if index == self.active:
            raise ValueError("cannot program the active context")
        self.tags[index] = tag

    def activate(self, index):
        self._index(index)
        if self.tags[index] is None:
            raise ValueError("cannot activate an unloaded context")
        changed = self.active != index
        self.active = index
        return changed

    def _next_transient(self, index):
        return self.reserved if index + 1 == len(self.tags) else index + 1

    def ensure(self, tag, *, pinned_slot=None, warm=False):
        self._tag(tag)
        # 命中只需选择已有槽；“无需编程”与“无需切换”是两个不同判断。
        if tag in self.tags:
            index = self.tags.index(tag)
            loaded = False
        elif pinned_slot is not None:
            if not 0 <= pinned_slot < self.reserved or self.tags[pinned_slot] is not None:
                raise ValueError("Pinned CIM weight context is not available")
            index = pinned_slot
            self.load(index, tag)
            loaded = not warm
        else:
            index = self.next_victim
            # 按轮转顺序找可写槽，跳过当前 active，避免覆盖正在选用的权重。
            if index == self.active:
                index = self._next_transient(index)
            self.load(index, tag)
            self.next_victim = self._next_transient(index)
            loaded = True
        # 两个返回值分别驱动上层的编程计数与 context 切换计数。
        return loaded, self.activate(index)
