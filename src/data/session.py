"""npz session 加载 + 按 `Cues` 切试次。

BDF 预处理由 `scripts/fetch_prep.py` 完成（0.1–45 Hz，250 Hz）。此模块读取生成的 NPZ。

任务标签来自 sync.csv 的 `Cues` 列（已固化进 npz 的 cues_label/cues_t0/cues_t1），
**不用 `*_annotations.json`**（其 description 有模板残留嫌疑）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 各范式的任务类别（Cues 列的逐字取值，2026-07-16 实测）
TASK_CUES: dict[str, tuple[str, ...]] = {
    "MI": ("Left", "Right"),
    "ME": ("Left", "Right"),
    "SSVEP": ("10 Hz", "11 Hz", "12 Hz", "13 Hz"),
}
# SSVEP 象限映射（ABCD Fig.2）：注视象限与频率类别完全混淆 —— 该范式只能做混淆分析，
# 不能作「任务保持」的证据。
SSVEP_QUADRANT = {"10 Hz": "上左", "13 Hz": "上右", "12 Hz": "下左", "11 Hz": "下右"}


@dataclass(frozen=True)
class Session:
    """一个 session 的全部分析所需数据。X 已是 0.1–45Hz / 250Hz。"""

    subject: str
    name: str
    X: np.ndarray  # (n_ch, T) EEG
    heo: np.ndarray  # (1, T) 水平 EOG
    ch_names: np.ndarray
    sfreq: float
    blink_t: np.ndarray  # 眨眼峰时刻（秒）—— EEG(FP1) 派生，仅作旁证
    cues_label: np.ndarray
    cues_t0: np.ndarray
    cues_t1: np.ndarray
    bridge_eeg_t: np.ndarray
    bridge_tobii_rt: np.ndarray
    npz: dict  # 原始 npz（含 tobii_* 列）

    @property
    def has_gaze(self) -> bool:
        """该 session 能否做注视探针：需要时基桥 + Tobii 注视列。"""
        return len(self.bridge_eeg_t) >= 3 and "tobii_GazePointX" in self.npz


def load_session(path: str | Path) -> Session:
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    p = Path(path)
    return Session(
        subject=p.parent.name,
        name=p.stem,
        X=d["X"],
        heo=d["heo"],
        ch_names=d["ch_names"],
        sfreq=float(d["sfreq"]),
        blink_t=d["blink_t"],
        cues_label=d["cues_label"],
        cues_t0=d["cues_t0"],
        cues_t1=d["cues_t1"],
        bridge_eeg_t=d["bridge_eeg_t"],
        bridge_tobii_rt=d["bridge_tobii_rt"],
        npz=d,
    )


def epoch_trials(
    sess: Session,
    paradigm: str,
    tmin: float = 1.0,
    tmax: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 Cues 任务段切 epoch。

    tmin/tmax 相对任务段**起点**。默认 1.0–4.0s：跳过起始约 1s 瞬态
    （实测 SSVEP 后 3s 的 CCA 准确率 100% > 全窗 97.5%，起始为瞬态）。

    返回 (epochs (n_ep,n_ch,n_t), y (n_ep,) 字符串标签, t0 (n_ep,) 任务段起点秒)。
    """
    want = TASK_CUES[paradigm]
    fs = sess.sfreq
    n_t = int(round((tmax - tmin) * fs))
    eps, ys, t0s = [], [], []
    for lab, a, b in zip(sess.cues_label, sess.cues_t0, sess.cues_t1):
        if lab not in want:
            continue
        if b - a < tmax - 0.05:  # 段太短，取不满窗
            continue
        i0 = int(round((a + tmin) * fs))
        if i0 < 0 or i0 + n_t > sess.X.shape[1]:
            continue
        eps.append(sess.X[:, i0 : i0 + n_t])
        ys.append(lab)
        t0s.append(a + tmin)
    if not eps:
        return (
            np.zeros((0, sess.X.shape[0], n_t), np.float32),
            np.zeros(0, "U16"),
            np.zeros(0),
        )
    return np.stack(eps), np.array(ys, dtype="U16"), np.array(t0s)


def blink_labels(t0: np.ndarray, win_s: float, blink_t: np.ndarray) -> np.ndarray:
    """每个 epoch 窗内是否有眨眼峰（0/1）。

    ⚠️ 该标签由数据集作者用 **FP1 额极 EEG 幅度阈值**算出（ABCD §F.1），**不是独立眼动真值**。
    仅作与既往工作可比的旁证，**不得作主判据**（主判据用 gaze_probe 的 Tobii 注视回归）。
    """
    bt = np.asarray(blink_t, dtype=np.float64)
    return np.array(
        [int(np.any((bt >= a) & (bt < a + win_s))) for a in t0], dtype=np.int64
    )
