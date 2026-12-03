"""从**特权**眼动信息估计眼动噪声协方差 Σ_ocular（只在训练期可得）。

这是 POP 里唯一「特权信息」真正进入方法的地方 —— 撞车重检轴5 判定 POP 的 GEVD 算子本身
无新意（Cohen 2022 GED 教程配方），故方法节的诚实表述是：
"POP is a known GEVD instance; our contribution is what we plug into Σ and how we measure it."
本模块就是那个 "what we plug into Σ"。
"""

from __future__ import annotations

import numpy as np

from src.thresholds import value


def blink_cov(
    X: np.ndarray,
    fs: float,
    blink_t: np.ndarray,
    half_win_s: float = value("half_window_s"),
) -> tuple[np.ndarray, int]:
    """眨眼瞬变的噪声协方差：取每个眨眼峰 ±half_win_s 的片段。

    半窗默认 0.2s：ABCD 报告眨眼时长 0.197 ± 0.041 s（Table 3 全体均值），故 ±0.2s 覆盖整个眨眼。

    ⚠️ `blink_t` 来自数据集的 `Blinks` 列 = 作者用 **FP1 额极 EEG** 阈值算的（ABCD §F.1），
    严格说**不是**独立于 EEG 的特权信号。它在这里只用于**定位时间窗**（不是当标签），
    且论文必须如实披露此来源。真正传感器独立的特权信号是 Tobii（见 `saccade_cov`）与 HEO 电极。

    返回 (Σ_ocular, 实际使用的片段数)。
    """
    n_half = int(round(half_win_s * fs))
    segs = []
    for t in np.asarray(blink_t, dtype=np.float64):
        c = int(round(t * fs))
        a, b = c - n_half, c + n_half
        if a < 0 or b > X.shape[1]:
            continue
        segs.append(X[:, a:b])
    if not segs:
        return np.eye(X.shape[0]), 0
    Z = np.concatenate(segs, axis=1).astype(np.float64)
    Z = Z - Z.mean(axis=1, keepdims=True)
    return (Z @ Z.T) / Z.shape[1], len(segs)


def saccade_cov(
    X: np.ndarray,
    fs: float,
    sacc_t0: np.ndarray,
    sacc_t1: np.ndarray,
) -> tuple[np.ndarray, int]:
    """扫视区间的噪声协方差。区间由 **Tobii** `GazeEventType=='Saccade'` 给出 —— 完全独立于 EEG，
    是本方法里最干净的特权信号。"""
    segs = []
    for a, b in zip(np.asarray(sacc_t0), np.asarray(sacc_t1)):
        i0, i1 = int(round(a * fs)), int(round(b * fs))
        if i0 < 0 or i1 > X.shape[1] or i1 - i0 < 2:
            continue
        segs.append(X[:, i0:i1])
    if not segs:
        return np.eye(X.shape[0]), 0
    Z = np.concatenate(segs, axis=1).astype(np.float64)
    Z = Z - Z.mean(axis=1, keepdims=True)
    return (Z @ Z.T) / Z.shape[1], len(segs)
