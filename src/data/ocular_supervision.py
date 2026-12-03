"""独立 EOG 事件监督及三臂匹配工具。

该模块只输出事件时刻与血缘，不接触 EEG 特征。下游三臂必须复用同一
``Sigma_task``、GEVD 实现、投影秩和重构几何。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from src.thresholds import value
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass(frozen=True)
class OcularEventArm:
    """一个眼动监督臂的不可变事件合同。"""

    provenance: str
    event_times: np.ndarray
    half_window_s: float

    def __post_init__(self) -> None:
        event_times = np.asarray(self.event_times, dtype=np.float64).copy()
        event_times.setflags(write=False)
        object.__setattr__(self, "event_times", event_times)


def derive_session_seed(base_seed: int, *stable_identifiers: str) -> int:
    """从稳定 session 标识派生 RNG seed，不依赖目录枚举位置。"""
    payload = "\x1f".join((str(base_seed), *stable_identifiers)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="big")


def _robust_z(signal: np.ndarray) -> np.ndarray:
    """用 MAD 计算稳健 z 分数；平线电极显式报错。"""
    center = np.median(signal)
    mad = np.median(np.abs(signal - center))
    scale_floor = np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(signal))))
    if not np.isfinite(mad) or mad <= scale_floor:
        raise ValueError("flat or invalid EOG electrode")
    return 0.6745 * (signal - center) / mad


def detect_eog_event_times(
    heo: np.ndarray,
    sfreq: float,
    *,
    z_threshold: float = value("event_detector_z"),
    min_distance_s: float = value("event_detector_min_distance_s"),
) -> np.ndarray:
    """从独立 HEO/EOG 通道检测正向眼动瞬变，返回秒时刻。

    输入通道先经 1--10 Hz 零相位带通，再用稳健 z 阈值和最小峰间距定位。
    HEO 只用于生成事件时刻，不得进入任何 EEG 探针特征。
    """
    signal = np.asarray(heo, dtype=np.float64).squeeze()
    if signal.ndim != 1 or signal.size < 16:
        raise ValueError("HEO must be a one-dimensional signal with at least 16 samples")
    if not np.isfinite(signal).all():
        raise ValueError("HEO contains non-finite samples")
    if not np.isfinite(sfreq) or sfreq <= 20.0:
        raise ValueError("sfreq must be finite and greater than 20 Hz")
    if z_threshold <= 0.0 or min_distance_s <= 0.0:
        raise ValueError("detection thresholds must be positive")

    # 关键：检测只读取独立 EOG，不读取任何头皮 EEG 通道。
    sos = butter(4, (1.0, 10.0), btype="bandpass", fs=sfreq, output="sos")
    try:
        filtered = sosfiltfilt(sos, signal)
    except ValueError as exc:
        if "padlen" in str(exc):
            raise ValueError("HEO is too short for zero-phase filtering") from exc
        raise
    robust_score = _robust_z(filtered)
    peaks, _ = find_peaks(
        robust_score,
        height=z_threshold,
        distance=max(1, int(round(min_distance_s * sfreq))),
    )
    return peaks.astype(np.float64) / sfreq


def _events_inside_windows(
    event_times: np.ndarray,
    task_windows: np.ndarray,
    half_window_s: float,
) -> np.ndarray:
    """仅保留协方差片段完整落在任务窗内的事件。"""
    times = np.asarray(event_times, dtype=np.float64)
    valid = np.zeros(times.shape, dtype=bool)
    for start, stop in task_windows:
        valid |= (times >= start + half_window_s) & (times < stop - half_window_s)
    return np.sort(times[valid])


def _sample_null_events(
    task_windows: np.ndarray,
    count: int,
    half_window_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """在有效任务时长上均匀采样置乱事件。"""
    starts = task_windows[:, 0] + half_window_s
    stops = task_windows[:, 1] - half_window_s
    lengths = stops - starts
    if np.any(lengths <= 0.0):
        raise ValueError("task windows are too short for the requested geometry")
    interval_index = rng.choice(len(task_windows), size=count, p=lengths / lengths.sum())
    sampled = np.array(
        [rng.uniform(starts[index], stops[index]) for index in interval_index],
        dtype=np.float64,
    )
    return np.sort(sampled)


def build_matched_event_arms(
    independent_eog_times: np.ndarray,
    eeg_fp1_times: np.ndarray,
    task_windows: np.ndarray,
    *,
    half_window_s: float = value("half_window_s"),
    seed: int = 0,
) -> dict[str, OcularEventArm]:
    """构造真实 EOG、置乱 EOG 与 EEG 派生三臂。

    两个实质事件源先限制到同一组任务窗，再下采样至相同事件数。置乱臂在
    同一有效任务时长内采样相同数量的中心点。因此三臂只改变监督来源，
    不改变事件数或每个协方差片段的长度。
    """
    windows = np.asarray(task_windows, dtype=np.float64)
    if windows.ndim != 2 or windows.shape[1] != 2 or len(windows) == 0:
        raise ValueError("task_windows must have shape (n, 2)")
    if not np.isfinite(windows).all() or np.any(windows[:, 1] <= windows[:, 0]):
        raise ValueError("task_windows must contain finite increasing bounds")
    if not np.isfinite(half_window_s) or half_window_s <= 0.0:
        raise ValueError("half_window_s must be positive")

    eog = _events_inside_windows(independent_eog_times, windows, half_window_s)
    eeg = _events_inside_windows(eeg_fp1_times, windows, half_window_s)
    if len(eog) == 0 or len(eeg) == 0:
        raise ValueError("no valid events in one or more substantive arms")

    rng = np.random.default_rng(seed)
    count = min(len(eog), len(eeg))
    if len(eog) > count:
        eog = np.sort(rng.choice(eog, size=count, replace=False))
    if len(eeg) > count:
        eeg = np.sort(rng.choice(eeg, size=count, replace=False))
    permuted = _sample_null_events(windows, count, half_window_s, rng)

    return {
        "independent_eog": OcularEventArm("independent_eog", eog, half_window_s),
        "permuted_eog": OcularEventArm(
            "permuted_independent_eog", permuted, half_window_s
        ),
        "eeg_fp1_derived": OcularEventArm("eeg_fp1_derived", eeg, half_window_s),
    }
