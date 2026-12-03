"""Sample comparator events outside the protection windows around detected ocular events.

This limits contamination of the comparator covariance by those detected events."""

from __future__ import annotations

import numpy as np

from src.thresholds import value


def ocular_free_intervals(
    task_windows: np.ndarray,
    ocular_times: np.ndarray,
    half_window_s: float,
    guard_s: float,
) -> np.ndarray:
    """任务窗内减去每个眼动事件 ±``guard_s`` 后剩下的可采样区间。

    返回 (n, 2) 区间；区间已按 ``half_window_s`` 内缩，使得区间内任一时刻为中心的
    ``2*half_window_s`` 协方差片段既落在任务窗内，也不含任何眼动事件。
    """
    windows = np.asarray(task_windows, dtype=np.float64)
    events = np.sort(np.asarray(ocular_times, dtype=np.float64))
    free: list[tuple[float, float]] = []
    for start, stop in windows:
        lower, upper = start + half_window_s, stop - half_window_s
        if upper <= lower:
            continue
        blocked = [
            (event - guard_s, event + guard_s)
            for event in events
            if event + guard_s > lower and event - guard_s < upper
        ]
        cursor = lower
        for block_start, block_stop in blocked:
            if block_start > cursor:
                free.append((cursor, min(block_start, upper)))
            cursor = max(cursor, block_stop)
            if cursor >= upper:
                break
        if cursor < upper:
            free.append((cursor, upper))
    return np.array([(a, b) for a, b in free if b > a], dtype=np.float64).reshape(-1, 2)


def sample_ocular_free_events(
    task_windows: np.ndarray,
    ocular_times: np.ndarray,
    count: int,
    rng: np.random.Generator,
    half_window_s: float = value("half_window_s"),
    guard_s: float = value("guard_s"),
) -> np.ndarray:
    """在无眼动区间上按长度加权均匀采样 ``count`` 个中心时刻。

    采样与污染臂唯一的差别是可采样支撑集；事件数、半窗、几何完全一致。
    可采样时长不足以放下 ``count`` 个片段时抛 ``ValueError``，由上层显式排除该 session。
    """
    if count < 1:
        raise ValueError("count must be positive")
    free = ocular_free_intervals(task_windows, ocular_times, half_window_s, guard_s)
    if len(free) == 0:
        raise ValueError("no ocular-free time inside the task windows")
    lengths = free[:, 1] - free[:, 0]
    if float(lengths.sum()) < count * 2.0 * half_window_s:
        raise ValueError("insufficient ocular-free time for the requested event count")
    index = rng.choice(len(free), size=count, p=lengths / lengths.sum())
    sampled = np.array(
        [rng.uniform(free[i, 0], free[i, 1]) for i in index], dtype=np.float64
    )
    return np.sort(sampled)
