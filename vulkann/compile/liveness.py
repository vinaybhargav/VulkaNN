"""
Static Buffer Liveness Aliasing Pass for @vulkann.compile v2.
Computes [first_use, last_use] intervals for intermediate IR tensors and
assigns aliased byte offsets via greedy interval coloring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .ir import IRGraph


def _eval_numel(shape: tuple[Any, ...], env: dict[str, int]) -> int:
    n = 1
    for d in shape:
        n *= d.eval(env) if hasattr(d, "eval") else int(d)
    return max(n, 1)


def _align_up(val: int, align: int = 256) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass
class LivenessReport:
    intervals: dict[int, tuple[int, int]]
    offsets: dict[int, int]
    sizes: dict[int, int]
    naive_peak_bytes: int
    aliased_peak_bytes: int
    savings_pct: float


def compute_liveness_aliasing(graph: IRGraph, env: dict[str, int] | None = None) -> LivenessReport:
    """Assign aliased workspace offsets to non-overlapping intermediate IR tensors."""
    if env is None:
        env = dict(graph.symbolic_dims)

    input_set = set(graph.input_ids) | set(graph.param_tensors.keys())
    output_set = set(graph.output_ids)

    first_def: dict[int, int] = {}
    last_use: dict[int, int] = {}
    sizes: dict[int, int] = {}

    for step, node in enumerate(graph.nodes):
        if node.out_id not in input_set and node.out_id not in output_set:
            first_def[node.out_id] = step
            last_use[node.out_id] = step
            n_bytes = _align_up(_eval_numel(node.shape, env) * 4, 256)
            sizes[node.out_id] = n_bytes
        for inp_id in node.inputs:
            if inp_id in last_use:
                last_use[inp_id] = step

    intervals: dict[int, tuple[int, int]] = {
        vid: (first_def[vid], last_use[vid]) for vid in first_def
    }

    naive_peak = sum(sizes.values())
    # Greedy interval coloring over byte ranges [offset, offset + size)
    active: list[tuple[int, int, int]] = []  # (end_step, offset, size)
    free_blocks: list[tuple[int, int]] = []  # (offset, size)
    offsets: dict[int, int] = {}
    peak = 0

    for vid in sorted(intervals.keys(), key=lambda k: intervals[k][0]):
        start, end = intervals[vid]
        sz = sizes[vid]

        still_active = []
        for a_end, a_off, a_sz in active:
            if a_end < start:
                free_blocks.append((a_off, a_sz))
            else:
                still_active.append((a_end, a_off, a_sz))
        active = still_active

        # Coalesce adjacent free blocks
        if len(free_blocks) > 1:
            free_blocks.sort()
            merged = [free_blocks[0]]
            for off, bsz in free_blocks[1:]:
                p_off, p_sz = merged[-1]
                if p_off + p_sz == off:
                    merged[-1] = (p_off, p_sz + bsz)
                else:
                    merged.append((off, bsz))
            free_blocks = merged

        placed_off = None
        for idx, (f_off, f_sz) in enumerate(free_blocks):
            if f_sz >= sz:
                placed_off = f_off
                if f_sz > sz:
                    free_blocks[idx] = (f_off + sz, f_sz - sz)
                else:
                    free_blocks.pop(idx)
                break

        if placed_off is None:
            placed_off = peak
            peak += sz

        offsets[vid] = placed_off
        active.append((end, placed_off, sz))

    savings = ((naive_peak - peak) / naive_peak * 100.0) if naive_peak > 0 else 0.0
    return LivenessReport(
        intervals=intervals,
        offsets=offsets,
        sizes=sizes,
        naive_peak_bytes=naive_peak,
        aliased_peak_bytes=peak,
        savings_pct=savings,
    )
