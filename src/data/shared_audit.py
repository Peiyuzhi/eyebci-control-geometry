"""Shared-design event construction for the surrogate sensitivity audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.thresholds import value

from .badchan import good_channels
from .ocular_null import sample_ocular_free_events
from .ocular_supervision import (
    OcularEventArm,
    build_matched_event_arms,
    detect_eog_event_times,
    derive_session_seed,
)
from .session import blink_labels, epoch_trials, load_session
from .subject import MIN_BLINK_SEG, SubjectExclusion


def blocked_group_ids(session_ids: np.ndarray) -> np.ndarray:
    """Return session groups, or five contiguous blocks for one-session data."""
    sessions = np.asarray(session_ids)
    if sessions.ndim != 1 or len(sessions) < 5:
        raise ValueError("session_ids must contain at least five epochs")
    ordered_sessions = list(dict.fromkeys(map(str, sessions)))
    if len(ordered_sessions) > 1:
        mapping = {name: index for index, name in enumerate(ordered_sessions)}
        return np.array([mapping[str(name)] for name in sessions], dtype=np.int64)

    groups = np.empty(len(sessions), dtype=np.int64)
    for group, indices in enumerate(np.array_split(np.arange(len(sessions)), 5)):
        groups[indices] = group
    return groups


def circular_shift_event_times(
    event_times: np.ndarray,
    task_windows: np.ndarray,
    *,
    half_window_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circularly shift an event train on concatenated within-session task time."""
    events = np.asarray(event_times, dtype=np.float64)
    windows = np.asarray(task_windows, dtype=np.float64)
    if events.ndim != 1:
        raise ValueError("event_times must be one-dimensional")
    if windows.ndim != 2 or windows.shape[1] != 2 or len(windows) == 0:
        raise ValueError("task_windows must have shape (n, 2)")
    if not np.isfinite(events).all() or not np.isfinite(windows).all():
        raise ValueError("events and task windows must be finite")
    if half_window_s <= 0.0:
        raise ValueError("half_window_s must be positive")

    starts = windows[:, 0] + half_window_s
    stops = windows[:, 1] - half_window_s
    lengths = stops - starts
    if np.any(lengths <= 0.0):
        raise ValueError("task windows are too short for the requested geometry")
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    coordinates = []
    for event in events:
        matches = np.flatnonzero((event >= starts) & (event < stops))
        if len(matches) != 1:
            raise ValueError("every event must lie in exactly one valid task window")
        index = int(matches[0])
        coordinates.append(cumulative[index] + event - starts[index])

    total = float(cumulative[-1])
    offset = float(rng.uniform(np.finfo(np.float64).eps, total))
    shifted_coordinates = np.mod(np.asarray(coordinates) + offset, total)
    shifted = []
    for coordinate in shifted_coordinates:
        index = min(
            int(np.searchsorted(cumulative[1:], coordinate, side="right")),
            len(starts) - 1,
        )
        shifted.append(starts[index] + coordinate - cumulative[index])
    return np.sort(np.asarray(shifted, dtype=np.float64))


def build_shared_audit_event_arms(
    independent_eog_times: np.ndarray,
    eeg_fp1_times: np.ndarray,
    task_windows: np.ndarray,
    *,
    half_window_s: float = value("half_window_s"),
    guard_s: float = value("guard_s"),
    seed: int,
) -> dict[str, OcularEventArm]:
    """Build all event arms atomically with shared count and task support."""
    matched = build_matched_event_arms(
        independent_eog_times,
        eeg_fp1_times,
        task_windows,
        half_window_s=half_window_s,
        seed=derive_session_seed(seed, "matched"),
    )
    independent = matched["independent_eog"]
    ocular_union = np.sort(
        np.concatenate(
            (
                np.asarray(independent_eog_times, dtype=np.float64),
                np.asarray(eeg_fp1_times, dtype=np.float64),
            )
        )
    )
    guarded = sample_ocular_free_events(
        task_windows,
        ocular_union,
        len(independent.event_times),
        np.random.default_rng(derive_session_seed(seed, "guarded")),
        half_window_s=half_window_s,
        guard_s=guard_s,
    )
    circular = circular_shift_event_times(
        independent.event_times,
        task_windows,
        half_window_s=half_window_s,
        rng=np.random.default_rng(derive_session_seed(seed, "circular")),
    )
    return {
        "independent_eog": independent,
        "uniform": OcularEventArm(
            "count_matched_uniform",
            matched["permuted_eog"].event_times,
            half_window_s,
        ),
        "guarded": OcularEventArm(
            "ocular_free_guarded",
            guarded,
            half_window_s,
        ),
        "circular": OcularEventArm(
            "within_session_circular_shift",
            circular,
            half_window_s,
        ),
        "fp1_derived": OcularEventArm(
            "eeg_fp1_derived",
            matched["eeg_fp1_derived"].event_times,
            half_window_s,
        ),
    }


def load_subject_shared_audit(
    subject_dir: Path,
    paradigm: str,
    tmin: float,
    tmax: float,
    *,
    use_robust_badchan: bool = True,
    seed: int,
    fixed_channels: tuple[str, ...] | list[str] | np.ndarray | None = None,
) -> dict:
    """Load one subject after atomically intersecting all audit event arms."""
    session_paths = sorted(subject_dir.glob("*.npz"))
    if not session_paths:
        raise SubjectExclusion("no_sessions", {"subject": subject_dir.name})

    bad_union = None
    channel_reference = None
    badchan_diagnostics: dict[str, dict] = {}
    per_session_good: dict[str, set[int]] = {}
    for session_path in session_paths:
        session = load_session(session_path)
        channels = np.array([str(channel) for channel in session.ch_names])
        if channel_reference is None:
            channel_reference = channels
        elif not np.array_equal(channels, channel_reference):
            raise SubjectExclusion(
                "channel_name_mismatch",
                {"subject": subject_dir.name, "session": session_path.stem},
            )
        good, diagnostics = good_channels(
            session.X,
            channels,
            session.npz["author_bad"],
            sfreq=session.sfreq,
            use_robust=use_robust_badchan,
        )
        per_session_good[session_path.stem] = set(good.tolist())
        bad_mask = np.ones(len(channels), dtype=bool)
        bad_mask[good] = False
        bad_union = bad_mask if bad_union is None else bad_union | bad_mask
        badchan_diagnostics[session_path.stem] = diagnostics

    if channel_reference is None or bad_union is None:
        raise SubjectExclusion("no_sessions", {"subject": subject_dir.name})
    if fixed_channels is None:
        keep = np.flatnonzero(~bad_union)
    else:
        channel_to_index = {
            str(channel): index for index, channel in enumerate(channel_reference)
        }
        fixed_names = tuple(map(str, fixed_channels))
        missing = [name for name in fixed_names if name not in channel_to_index]
        if missing:
            raise SubjectExclusion(
                "fixed_channel_missing",
                {"subject": subject_dir.name, "channels": missing},
            )
        keep = np.array([channel_to_index[name] for name in fixed_names], dtype=int)
        for session_name, session_good in per_session_good.items():
            bad_fixed = [
                str(channel_reference[index])
                for index in keep
                if index not in session_good
            ]
            if bad_fixed:
                raise SubjectExclusion(
                    "fixed_channel_quality_failure",
                    {
                        "subject": subject_dir.name,
                        "session": session_name,
                        "channels": bad_fixed,
                    },
                )
    channels_kept = channel_reference[keep]

    arm_names = (
        "independent_eog",
        "uniform",
        "guarded",
        "circular",
        "fp1_derived",
    )
    covariance_sums: dict[str, np.ndarray | None] = {
        name: None for name in arm_names
    }
    covariance_counts = {name: 0 for name in arm_names}
    epochs_all: list[np.ndarray] = []
    task_labels_all: list[np.ndarray] = []
    ocular_labels_all: list[np.ndarray] = []
    session_ids_all: list[np.ndarray] = []
    session_diagnostics: dict[str, dict] = {}
    sfreq = None
    window_s = tmax - tmin

    from ..method.ocular_cov import blink_cov

    for session_path in session_paths:
        session = load_session(session_path)
        sfreq = float(session.sfreq)
        epochs, task_labels, starts = epoch_trials(session, paradigm, tmin, tmax)
        if len(epochs) == 0:
            session_diagnostics[session_path.stem] = {"status": "no_task_epochs"}
            continue
        task_windows = np.column_stack((starts, starts + window_s))
        try:
            eog_times = detect_eog_event_times(session.heo, session.sfreq)
            arms = build_shared_audit_event_arms(
                eog_times,
                session.blink_t,
                task_windows,
                seed=derive_session_seed(seed, subject_dir.name, session_path.stem),
            )
            session_covariances = {}
            for name, arm in arms.items():
                covariance, count = blink_cov(
                    session.X.astype(np.float64)[keep],
                    session.sfreq,
                    arm.event_times,
                    half_win_s=arm.half_window_s,
                )
                if count != len(arm.event_times):
                    raise ValueError("event geometry produced truncated segments")
                session_covariances[name] = (covariance, count)
        except ValueError as exc:
            session_diagnostics[session_path.stem] = {
                "status": "excluded",
                "reason": str(exc),
            }
            continue

        epochs_all.append(epochs.astype(np.float64)[:, keep, :])
        task_labels_all.append(task_labels)
        ocular_labels_all.append(
            blink_labels(
                starts,
                window_s,
                arms["independent_eog"].event_times,
            )
        )
        session_ids_all.append(
            np.repeat(np.array([session_path.stem]), len(task_labels))
        )
        for name, (covariance, count) in session_covariances.items():
            weighted = covariance * count
            covariance_sums[name] = (
                weighted
                if covariance_sums[name] is None
                else covariance_sums[name] + weighted
            )
            covariance_counts[name] += count
        session_diagnostics[session_path.stem] = {
            "status": "included",
            "n_events_per_arm": int(len(arms["independent_eog"].event_times)),
            "n_task_epochs": int(len(task_labels)),
        }

    counts = set(covariance_counts.values())
    if not epochs_all or len(counts) != 1 or min(counts) < MIN_BLINK_SEG:
        raise SubjectExclusion(
            "insufficient_shared_events",
            {
                "subject": subject_dir.name,
                "counts": covariance_counts,
                "session_diagnostics": session_diagnostics,
            },
        )
    ocular_labels = np.concatenate(ocular_labels_all)
    if not np.array_equal(np.unique(ocular_labels), np.array([0, 1])):
        raise SubjectExclusion(
            "single_class_probe_labels",
            {"subject": subject_dir.name},
        )
    session_ids = np.concatenate(session_ids_all)
    groups = blocked_group_ids(session_ids)
    arms_payload = {
        name: {
            "sigma_ocular": covariance_sums[name] / covariance_counts[name],
            "n_ocular_seg": int(covariance_counts[name]),
            "y_ocular": ocular_labels.copy(),
        }
        for name in arm_names
    }
    included_sessions = [
        name
        for name, diagnostics in session_diagnostics.items()
        if diagnostics["status"] == "included"
    ]
    return {
        "epochs": np.concatenate(epochs_all),
        "y_task": np.concatenate(task_labels_all),
        "y_ocular": ocular_labels,
        "groups": groups,
        "session_ids": session_ids,
        "arms": arms_payload,
        "fs": sfreq,
        "ch_names": channels_kept,
        "included_sessions": included_sessions,
        "session_diagnostics": session_diagnostics,
        "badchan_diag": badchan_diagnostics,
    }
