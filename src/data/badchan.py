"""坏导剔除 —— **不是可选的预处理，是 POP 正确性的前提**。

## 坏导检测依据

不剔坏导时，POP 找到的「眼动主导子空间」**根本不是眼动**：头一个空间模式的权重集中在
**PO3 / Oz / O1 / POz / CP5** 等枕区-中央通道，额极/枕区权重比只有 **0.3–0.5x**
—— 而眨眼在 FP1 的峰幅是 **190µV**（decisions_log §G 实测），该比值应远大于 1。

坏导的噪声方差巨大，淹没了眨眼协方差 ⇒ **GEVD 找到的是坏导，不是眨眼** ⇒
「POP 降泄漏」实际是「POP 剔坏导」⇒ 据此得出的一切结论（含「特权信息无净增益」的负面结论）**全部无效**。

剔除数据集级的 11 个作者标记坏导后，S02 的模式1 变成
`Fpz(1.0) Fp1(1.0) Fp2(0.83) AF3(0.76) AF4(0.67)`、额/枕比 **10.7x** = 教科书级眨眼地形图，
最大广义特征值从 38.26 掉到 7.28（那个 38 就是坏导）。但 S03/S08 仍不正常
⇒ 存在**被试/session 特异**的坏导，数据集级名单盖不住 ⇒ 需逐 session 稳健检测。

这反过来印证了数据集作者 ABCD 那篇论文的立论（*Automatic Blink-based **Bad EEG channels**
Detection*）：「faulty channels introduce more disruptive artifacts than the information they carry」。

## 全局方差 z 分数的局限

原实现对**全局 log 方差**做 median/MAD 稳健 z，|z|>3 判坏。该判据隐含
「各通道方差可交换」的假设，而头皮方差有系统性的前后梯度：额极正压在眼睛上，
眨眼/扫视/慢漂移的功率是**生理的、持续的**，不是仪器故障。

实测（37 个开发 MI session，`data/derived/MI/S01..S15`）：

- Fp1/Fpz/Fp2 的 log 方差中位数 `-18.884819 / -18.825690 / -18.953870`，
  而 60 导逐通道中位数的中位数是 `-19.538707`，即持续约 2 倍的方差富余；
  跨通道 MAD 尺度中位仅 `0.337`
  ⇒ 三导各在 **16/37** 个 session 被判坏，AF3 8 次、AF4 7 次。
- 经 `derive_shared_good_channels` 取交集后额极**全灭**，冻结蒙太奇只剩 22 导
  且不含任何 Fp/AF —— 于是「眼动清洗」是在几乎没有眼动伪迹的通道上做的。
- 换成对**通道内稳健 SD**（MAD-SD）做同样的 z 也救不回来（Fp1 仍被判坏 10/37）：
  说明富余的是**持续**的眼动功率，不是稀疏眨眼瞬变把方差拉高。
- 因此改阈值只是挪动误判率，不能消除混淆；必须换一个**与幅度无关**的判据。

**能分开二者的物理性质是空间冗余。** 容积传导使任何健康头皮导都能被邻导高度预测，
与它自身幅度多大无关；而仪器故障（脱落、悬空、接触不良）破坏这种冗余。实测：
被旧判据判坏的额极导，与邻导的 max|r| 中位数为
`Fp1 0.9786 / Fp2 0.9771 / Fpz 0.9771 / AF3 0.9964 / AF4 0.9982`
—— 全头**最不像**仪器故障；而真正可疑的导落在阈值下方
（`PO3` 中位 0.4458、最小 0.1019；`F1` 中位 0.4761、最小 0.1469）。

修后判据 = 退化守卫 ∪ 空间冗余判据，阈值 0.40 与 1% 逐字取自 PREP
（Bigdely-Shamlo, Mullen, Kothe, Su & Robbins 2015, *Front. Neuroinform.* 9:16
的 noisy-by-correlation 判据），**不在本方向重新调参**。

副作用（同样实测）：旧判据的误判还会把跨通道 MAD 撑大，从而**掩盖真故障** ——
合成montage里把 C4 换成 12 倍幅度的独立噪声后，旧判据一个都没判出来。
"""

from __future__ import annotations

import numpy as np

from src.thresholds import value

# 空间冗余判据（PREP 默认值）：窗内与任一其它通道的 max|r| 低于该值即「不相关」。
CORRELATION_THRESHOLD = value("bad_channel_correlation")
# 「不相关」窗占比超过该值即判坏导（PREP 默认 bad time threshold）。
BAD_WINDOW_FRACTION = value("bad_channel_window_fraction")
# 相关性统计窗长（秒）。PREP 用 1 s 窗。
CORRELATION_WINDOW_S = value("bad_channel_window_s")


def author_bad_mask(ch_names, author_bad) -> np.ndarray:
    """数据集级作者标记坏导（ABCD §II.F.3 逐字：10 个持续故障 + P4 桥接）。

    ⚠️ 大小写不一致：npz 的 ch_names 是混合大小写（`Oz`/`POz`/`Fp1`），
    而作者名单是全大写（`OZ`/`POZ`）—— 必须大小写无关匹配，否则静默漏剔。
    """
    bad = {str(b).upper() for b in author_bad}
    return np.array([str(c).upper() in bad for c in ch_names], bool)


def degenerate_mask(X: np.ndarray) -> np.ndarray:
    """退化通道：含非有限样本，或通道内稳健尺度为 0（平线/短路）。"""
    x = np.asarray(X, dtype=np.float64)
    nonfinite = ~np.isfinite(x).all(axis=1)
    center = np.median(np.where(np.isfinite(x), x, 0.0), axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(x - center), axis=1)
    return nonfinite | ~(scale > 0.0)


def uncorrelated_mask(
    X: np.ndarray,
    sfreq: float,
    r_thresh: float = CORRELATION_THRESHOLD,
    bad_window_fraction: float = BAD_WINDOW_FRACTION,
    window_s: float = CORRELATION_WINDOW_S,
) -> tuple[np.ndarray, np.ndarray]:
    """PREP 的 noisy-by-correlation 判据。返回 (坏导掩码, 逐通道坏窗占比)。

    逐个不重叠窗计算每通道与**任一**其它通道的 max|Pearson r|；低于阈值记一个
    坏窗。坏窗占比超过 ``bad_window_fraction`` 判坏。该统计与通道幅度无关，
    因此不会因为额极的生理眼动功率而误判。
    """
    x = np.asarray(X, dtype=np.float64)
    n_channels, n_samples = x.shape
    if n_channels < 2:
        return np.zeros(n_channels, bool), np.zeros(n_channels)
    width = max(2, int(round(window_s * sfreq)))
    n_windows = n_samples // width
    if n_windows < 1:
        return np.zeros(n_channels, bool), np.zeros(n_channels)

    bad_windows = np.zeros(n_channels)
    for index in range(n_windows):
        segment = x[:, index * width : (index + 1) * width]
        segment = segment - segment.mean(axis=1, keepdims=True)
        usable = segment.std(axis=1) > 0.0
        correlation = np.zeros((n_channels, n_channels))
        if usable.sum() > 1:
            usable_index = np.flatnonzero(usable)
            correlation[np.ix_(usable_index, usable_index)] = np.corrcoef(
                segment[usable]
            )
        np.fill_diagonal(correlation, 0.0)
        max_correlation = np.nanmax(np.abs(correlation), axis=1)
        bad_windows += max_correlation < r_thresh
    fraction = bad_windows / n_windows
    return fraction > bad_window_fraction, fraction


def robust_bad_mask(X: np.ndarray, *, sfreq: float) -> np.ndarray:
    """逐 session 稳健坏导检测：退化守卫 ∪ PREP 空间冗余判据。

    ``sfreq`` 是关键字参数，且没有默认值：旧签名 ``robust_bad_mask(X, z_thresh)``
    的调用点必须显式改写，避免把采样率当成阈值静默传错。
    """
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError("sfreq must be finite and positive")
    uncorrelated, _ = uncorrelated_mask(X, sfreq)
    return degenerate_mask(X) | uncorrelated


def good_channels(
    X: np.ndarray, ch_names, author_bad, *, sfreq: float, use_robust: bool = True
) -> tuple[np.ndarray, dict]:
    """返回 (保留通道下标, 诊断)。作者名单 ∪ 逐 session 稳健检测。"""
    m_auth = author_bad_mask(ch_names, author_bad)
    if use_robust:
        m_rob = robust_bad_mask(X, sfreq=sfreq)
    else:
        m_rob = np.zeros(len(ch_names), bool)
    bad = m_auth | m_rob
    keep = np.flatnonzero(~bad)
    return keep, {
        "n_total": int(len(ch_names)),
        "n_author_bad": int(m_auth.sum()),
        "n_robust_bad": int(m_rob.sum()),
        "n_bad_union": int(bad.sum()),
        "n_keep": int(len(keep)),
        "robust_bad_names": [str(c) for c, b in zip(ch_names, m_rob) if b],
    }
