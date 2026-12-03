"""Construct the fixed full-event evaluation labels for Eye-BCI."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src.thresholds import value

from .ocular_supervision import _events_inside_windows, detect_eog_event_times
from .session import blink_labels, epoch_trials, load_session
from .shared_audit import load_subject_shared_audit
from .subject import SubjectExclusion

HALF_WINDOW_S = value("half_window_s")


def label_sha256(labels: np.ndarray) -> str:
    """标签向量的稳定指纹；用于断言跨 seed / 跨臂逐位一致。"""
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(labels, dtype=np.int64)).view(np.uint8)
    ).hexdigest()


def full_ocular_labels(
    subject_dir: Path,
    paradigm: str,
    tmin: float,
    tmax: float,
    included_sessions: set[str],
) -> tuple[np.ndarray, int]:
    """按 included session 顺序拼出完整 HEOG 占用标签，并返回合格事件总数。

    只保留 ±0.2 s 协方差片段完整落在任务窗内的事件（边界事件剔除），
    与算子臂用的可容许性规则同一条，不新增任何筛选。
    """
    labels: list[np.ndarray] = []
    n_events = 0
    window_s = tmax - tmin
    for session_path in sorted(subject_dir.glob("*.npz")):
        if session_path.stem not in included_sessions:
            continue
        session = load_session(session_path)
        _, task_labels, starts = epoch_trials(session, paradigm, tmin, tmax)
        if len(task_labels) == 0:
            raise SubjectExclusion(
                "included_session_without_epochs",
                {"subject": subject_dir.name, "session": session_path.stem},
            )
        task_windows = np.column_stack((starts, starts + window_s))
        events = _events_inside_windows(
            detect_eog_event_times(session.heo, session.sfreq),
            task_windows,
            HALF_WINDOW_S,
        )
        n_events += int(len(events))
        labels.append(blink_labels(starts, window_s, events))
    if not labels:
        raise SubjectExclusion("no_included_sessions", {"subject": subject_dir.name})
    return np.concatenate(labels), n_events


def load_subject_full_label_audit(
    subject_dir: Path,
    paradigm: str,
    tmin: float,
    tmax: float,
    *,
    use_robust_badchan: bool = True,
    seed: int,
    fixed_channels: tuple[str, ...] | list[str] | np.ndarray | None = None,
) -> dict:
    """复用计数匹配的加载链，以完整 HEOG 占用作评价标签。"""
    subject = load_subject_shared_audit(
        subject_dir,
        paradigm,
        tmin,
        tmax,
        use_robust_badchan=use_robust_badchan,
        seed=seed,
        fixed_channels=fixed_channels,
    )
    matched_labels = subject["y_ocular"]
    full_labels, n_events = full_ocular_labels(
        subject_dir,
        paradigm,
        tmin,
        tmax,
        set(subject["included_sessions"]),
    )
    # epoch 数必须与计数匹配分析逐一对应，否则说明 session 顺序或纳入集合漂移了
    if len(full_labels) != len(matched_labels):
        raise RuntimeError(
            f"{subject_dir.name}: full-label length {len(full_labels)} "
            f"!= matched-label length {len(matched_labels)}"
        )
    # count-match 只会**丢**事件，永远不会造出新事件：旧正例必须是新正例的子集
    if np.any((matched_labels == 1) & (full_labels == 0)):
        raise RuntimeError(
            f"{subject_dir.name}: matched-positive epochs missing from full labels"
        )
    if not np.array_equal(np.unique(full_labels), np.array([0, 1])):
        raise SubjectExclusion(
            "single_class_probe_labels_full",
            {
                "subject": subject_dir.name,
                "n_positive": int(np.sum(full_labels)),
                "n_epochs": int(len(full_labels)),
            },
        )
    subject["y_ocular"] = full_labels
    subject["y_ocular_matched_reference"] = matched_labels
    subject["n_heog_full_events"] = n_events
    subject["full_label_sha256"] = label_sha256(full_labels)
    for arm in subject["arms"].values():
        arm["y_ocular"] = full_labels.copy()
    return subject
