"""Shared, bounded baseline grid for the TEP and REST PCIst sweeps.

Only the baseline start changes; every interval has the same end. The PCIst
calculation itself is supplied by the original PCIst library in both pipelines.
"""

import math
import numbers


def pcist_baseline_windows(*, start_ms, end_ms, step_ms, min_duration_ms,
                          available_window_ms=None):
    """Return shortest-to-longest baseline intervals, including the lower bound.

The final step can be shorter than ``step_ms`` to include ``start_ms`` exactly.
No interval extends beyond the requested or available data range.
"""
    def finite(value, name):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(name + " must be a finite number")
        return float(value)

    start = finite(start_ms, "start_ms")
    end = finite(end_ms, "end_ms")
    step = finite(step_ms, "step_ms")
    duration = finite(min_duration_ms, "min_duration_ms")
    if step <= 0 or duration <= 0:
        raise ValueError("step_ms and min_duration_ms must be positive")
    if start >= end:
        raise ValueError("start_ms must precede end_ms")
    if available_window_ms is not None:
        if len(available_window_ms) != 2:
            raise ValueError("available_window_ms must have two bounds")
        lo = finite(available_window_ms[0], "available start")
        hi = finite(available_window_ms[1], "available end")
        if lo >= hi:
            raise ValueError("Available window must have increasing bounds")
        start, end = max(start, lo), min(end, hi)
    latest = end - duration
    tolerance = 1e-9
    if start > latest + tolerance:
        raise ValueError("Insufficient available interval for the minimum baseline duration")
    count = int(math.floor(max(0., latest - start) / step + 1e-10)) + 1
    starts = [latest - i * step for i in range(count)]
    if abs(starts[-1] - start) <= tolerance:
        starts[-1] = start
    else:
        starts.append(start)
    return [(value, end) for value in starts]
