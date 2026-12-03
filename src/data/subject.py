"""装配被试级试次、通道和协方差。

## 协方差估计

**诊断依据**：第一个「眼动主导」空间模式本应是额极眨眼地形图（FP1 峰幅实测中位 151.3µV，
ABCD 报 160.1±56.4；FP1/Oz 比中位 9.0，即 blink_t 时刻本身完全正确）。但实测该模式的权重集中在
**PO3 / Oz / CP5** 等枕区-中央通道，额极/枕区比中位仅 **0.72** ⇒ **GEVD 找到的根本不是眨眼。**

### 坏导对 Σ_ocular 的影响
数据集级 11 个作者标记坏导（ABCD §II.F.3）+ 被试特异坏导的噪声方差巨大，压过眨眼协方差。
⇒ 探针分数下降可能来自坏导被移除。
**修**：`badchan.good_channels()`（作者名单 ∪ 逐 session 稳健 MAD 检测）。额/枕比中位 0.72 → 1.09。

### 协方差的时间范围
`Σ_ocular` 取自**整段连续记录**的眨眼窗 —— 其中包含开头 31.9s 的 `Welcome`、`Break`、`Random`、
结尾 `Goodbye`，这些时段被试会动、电极在稳定，伪迹远多于任务段；而 `Σ_task` **只取干净的 MI 任务段**。
两者来自**不可比时段** ⇒ 任何「任务段之外更常见的伪迹」都会拿到巨大的广义特征值
（实测见过 38–46，而干净眨眼方向只有 ~7）⇒ GEVD 选中的是时段差异，不是眼动。
**修**：眨眼窗**只取落在任务段内的**，两个协方差同时段可比。额/枕比中位 1.09 → **2.06**，
额极主导的被试 13/23 → **20/23**。个别被试 S22 2.31→15.51、S30 0.97→9.68、S23 0.78→6.03。

**代价**：可用眨眼数下降（如 S30 90→5）⇒ Σ_o 估计更噪。故 `MIN_BLINK_SEG` 门槛必须守住，
不足的被试**排除**而不是硬算。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.thresholds import value

from .badchan import good_channels
from .ocular_supervision import (
    build_matched_event_arms,
    derive_session_seed,
    detect_eog_event_times,
)
from .session import blink_labels, epoch_trials, load_session

MIN_BLINK_SEG = value("minimum_trials_per_class")


class SubjectExclusion(ValueError):
    """可序列化的被试/session 排除原因。"""

    def __init__(self, code: str, details: dict | None = None) -> None:
        self.code = code
        self.details = details or {}
        super().__init__(code)


def derive_shared_good_channels(subject_dirs: list[Path]) -> np.ndarray:
    """取开发集所有 session 稳健合格通道的交集，保持原始通道顺序。"""
    channel_reference = None
    shared_good = None
    n_sessions = 0
    for subject_dir in subject_dirs:
        for session_path in sorted(subject_dir.glob("*.npz")):
            session = load_session(session_path)
            channels = np.array([str(channel) for channel in session.ch_names])
            if channel_reference is None:
                channel_reference = channels
            elif not np.array_equal(channels, channel_reference):
                raise SubjectExclusion(
                    "channel_name_mismatch",
                    {"session": session_path.stem, "subject": subject_dir.name},
                )
            keep, _ = good_channels(
                session.X,
                channels,
                session.npz["author_bad"],
                sfreq=session.sfreq,
                use_robust=True,
            )
            good_names = {str(channels[index]) for index in keep}
            shared_good = (
                good_names if shared_good is None else shared_good & good_names
            )
            n_sessions += 1
    if channel_reference is None or shared_good is None or n_sessions == 0:
        raise SubjectExclusion("no_sessions_for_shared_montage")
    ordered = np.array(
        [channel for channel in channel_reference if channel in shared_good]
    )
    if len(ordered) < 2:
        raise SubjectExclusion(
            "insufficient_shared_good_channels",
            {"n_sessions": n_sessions, "n_channels": int(len(ordered))},
        )
    return ordered


def load_subject(
    sub_dir: Path,
    paradigm: str,
    tmin: float,
    tmax: float,
    use_robust_badchan: bool = True,
) -> dict | None:
    """装配一个被试的全部分析输入。返回 None 表示该被试不可判。

    返回 dict: epochs / y_task / y_blink / sigma_ocular / fs / ch_names / diag
    """
    win = tmax - tmin
    paths = sorted(sub_dir.glob("*.npz"))
    if not paths:
        return None

    # 第一趟：坏导判定必须**逐被试统一**（跨 session 取并集）。
    # 逐 session 各判各的会让同一被试不同 session 保留不同通道数
    # -> 跨 session 累加 Σ_ocular 时 (49,49) 与 (45,45) 无法相加（实测踩过）。
    # 且被试内蒙太奇本就应当一致，否则同一被试的 session 之间不可比。
    bad_union, ch_ref, diag = None, None, {}
    for sp in paths:
        s = load_session(sp)
        ch = np.array([str(c) for c in s.ch_names])
        if ch_ref is None:
            ch_ref = ch
        elif not np.array_equal(ch, ch_ref):
            return None  # 同一被试内通道命名不一致 -> 不可判，宁可排除
        keep, d = good_channels(
            s.X, ch, s.npz["author_bad"], sfreq=s.sfreq, use_robust=use_robust_badchan
        )
        m = np.ones(len(ch), bool)
        m[keep] = False  # m = 坏导掩码
        bad_union = m if bad_union is None else (bad_union | m)
        diag[sp.stem] = d
    keep = np.flatnonzero(~bad_union)
    ch_keep = ch_ref[keep]
    diag["_union"] = {"n_keep": int(len(keep)), "n_bad_union": int(bad_union.sum())}

    E, Y, B, cov_acc, cov_n = [], [], [], None, 0
    fs = None
    for sp in paths:
        s = load_session(sp)
        fs = s.sfreq

        eps, y, t0 = epoch_trials(s, paradigm, tmin, tmax)
        if len(eps) == 0:
            continue

        # 只用**落在任务段内**的眨眼估 Σ_ocular，与 Σ_task 同时段可比
        bt = np.asarray(s.blink_t, dtype=np.float64)
        in_task = np.zeros(len(bt), bool)
        for a in t0:
            in_task |= (bt >= a) & (bt < a + win)

        from ..method.ocular_cov import blink_cov  # 延迟导入避免循环依赖

        c, n = blink_cov(s.X.astype(np.float64)[keep], fs, bt[in_task], half_win_s=value("half_window_s"))
        if n > 0:
            cov_acc = c * n if cov_acc is None else cov_acc + c * n
            cov_n += n

        E.append(eps.astype(np.float64)[:, keep, :])
        Y.append(y)
        B.append(blink_labels(t0, win, s.blink_t))

    if not E or cov_n < MIN_BLINK_SEG:
        return None
    y_blink = np.concatenate(B)
    if len(np.unique(y_blink)) < 2:
        return None

    return {
        "epochs": np.concatenate(E),
        "y_task": np.concatenate(Y),
        "y_blink": y_blink,
        "sigma_ocular": cov_acc / cov_n,
        "n_ocular_seg": int(cov_n),
        "fs": fs,
        "ch_names": ch_keep,
        "badchan_diag": diag,
    }


def load_subject_matched_arms(
    sub_dir: Path,
    paradigm: str,
    tmin: float,
    tmax: float,
    use_robust_badchan: bool = True,
    seed: int = 0,
    fixed_channels: tuple[str, ...] | list[str] | np.ndarray | None = None,
) -> dict:
    """从同一批 epoch 构造三种事件定义，并记录各自来源。

    三臂分别使用独立 HEO/EOG、任务窗内置乱 EOG 和历史 FP1 派生事件。
    旧 ``load_subject`` 保持不变，避免把历史结果静默改写为新协议。
    """
    win = tmax - tmin
    paths = sorted(sub_dir.glob("*.npz"))
    if not paths:
        raise SubjectExclusion("no_sessions", {"subject": sub_dir.name})

    bad_union, ch_ref, badchan_diag = None, None, {}
    fixed_names = None if fixed_channels is None else tuple(map(str, fixed_channels))
    for session_path in paths:
        session = load_session(session_path)
        channels = np.array([str(channel) for channel in session.ch_names])
        if ch_ref is None:
            ch_ref = channels
        elif not np.array_equal(channels, ch_ref):
            raise SubjectExclusion(
                "channel_name_mismatch",
                {"subject": sub_dir.name, "session": session_path.stem},
            )
        keep, diagnostics = good_channels(
            session.X,
            channels,
            session.npz["author_bad"],
            sfreq=session.sfreq,
            use_robust=use_robust_badchan,
        )
        bad_mask = np.ones(len(channels), dtype=bool)
        bad_mask[keep] = False
        bad_union = bad_mask if bad_union is None else (bad_union | bad_mask)
        badchan_diag[session_path.stem] = diagnostics

    if fixed_names is None:
        keep = np.flatnonzero(~bad_union)
    else:
        channel_to_index = {str(channel): index for index, channel in enumerate(ch_ref)}
        missing = [name for name in fixed_names if name not in channel_to_index]
        if missing:
            raise SubjectExclusion(
                "fixed_channel_missing",
                {"subject": sub_dir.name, "channels": missing},
            )
        keep = np.array([channel_to_index[name] for name in fixed_names], dtype=int)
        for session_name, diagnostics in badchan_diag.items():
            session = load_session(sub_dir / f"{session_name}.npz")
            session_keep, _ = good_channels(
                session.X,
                ch_ref,
                session.npz["author_bad"],
                sfreq=session.sfreq,
                use_robust=use_robust_badchan,
            )
            bad_fixed = [
                str(ch_ref[index])
                for index in keep
                if index not in set(session_keep.tolist())
            ]
            if bad_fixed:
                raise SubjectExclusion(
                    "fixed_channel_quality_failure",
                    {
                        "subject": sub_dir.name,
                        "session": session_name,
                        "channels": bad_fixed,
                    },
                )
    ch_keep = ch_ref[keep]
    badchan_diag["_union"] = {
        "n_keep": int(len(keep)),
        "n_bad_union": int(bad_union.sum()),
    }

    arm_names = ("independent_eog", "permuted_eog", "eeg_fp1_derived")
    covariance_sum = {name: None for name in arm_names}
    covariance_count = {name: 0 for name in arm_names}
    ocular_labels: dict[str, list[np.ndarray]] = {name: [] for name in arm_names}
    supervision_diag: dict[str, dict] = {}
    epochs_all, task_labels_all = [], []
    fs = None

    from ..method.ocular_cov import blink_cov

    for session_path in paths:
        session = load_session(session_path)
        fs = session.sfreq
        epochs, task_labels, epoch_starts = epoch_trials(session, paradigm, tmin, tmax)
        if len(epochs) == 0:
            supervision_diag[session_path.stem] = {"status": "no_task_epochs"}
            continue

        task_windows = np.column_stack((epoch_starts, epoch_starts + win))
        try:
            eog_times = detect_eog_event_times(session.heo, session.sfreq)
            matched = build_matched_event_arms(
                eog_times,
                session.blink_t,
                task_windows,
                half_window_s=value("half_window_s"),
                seed=derive_session_seed(seed, sub_dir.name, session_path.stem),
            )
        except ValueError as exc:
            # 标签缺失在诊断中显式留痕；该 session 对三臂一并排除。
            supervision_diag[session_path.stem] = {
                "status": "excluded",
                "reason": str(exc),
            }
            continue

        epochs_all.append(epochs.astype(np.float64)[:, keep, :])
        task_labels_all.append(task_labels)
        for name, arm in matched.items():
            covariance, count = blink_cov(
                session.X.astype(np.float64)[keep],
                session.sfreq,
                arm.event_times,
                half_win_s=arm.half_window_s,
            )
            if count != len(arm.event_times):
                raise RuntimeError("matched-arm geometry produced truncated segments")
            weighted = covariance * count
            covariance_sum[name] = (
                weighted
                if covariance_sum[name] is None
                else covariance_sum[name] + weighted
            )
            covariance_count[name] += count
            ocular_labels[name].append(blink_labels(epoch_starts, win, arm.event_times))
        supervision_diag[session_path.stem] = {
            "status": "included",
            "n_events_per_arm": int(len(matched["independent_eog"].event_times)),
        }

    counts = set(covariance_count.values())
    if not epochs_all or len(counts) != 1 or min(counts) < MIN_BLINK_SEG:
        raise SubjectExclusion(
            "insufficient_matched_events",
            {
                "subject": sub_dir.name,
                "counts": covariance_count,
                "session_diagnostics": supervision_diag,
            },
        )

    arms = {}
    provenance = {
        "independent_eog": "independent_eog",
        "permuted_eog": "permuted_independent_eog",
        "eeg_fp1_derived": "eeg_fp1_derived",
    }
    for name in arm_names:
        labels = np.concatenate(ocular_labels[name])
        arms[name] = {
            "sigma_ocular": covariance_sum[name] / covariance_count[name],
            "n_ocular_seg": int(covariance_count[name]),
            "y_ocular": labels,
            "provenance": provenance[name],
            "half_window_s": value("half_window_s"),
        }

    return {
        "epochs": np.concatenate(epochs_all),
        "y_task": np.concatenate(task_labels_all),
        "arms": arms,
        "fs": fs,
        "ch_names": ch_keep,
        "badchan_diag": badchan_diag,
        "supervision_diag": supervision_diag,
    }
