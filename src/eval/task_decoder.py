"""任务解码器 —— 8--30 Hz + CSP + LDA。

## 频带选择

旧解码器在 **0.1--45 Hz 宽带**上取每通道 log 方差。左右手 MI/ME 的判别信息是
感觉运动 mu(8--13 Hz)/beta(13--30 Hz) 节律的**偏侧化 ERD**，其功率比 <4 Hz 漂移和
额极眼动功率小一到两个数量级 ⇒ 宽带方差把判别成分埋掉。ME confirm 实测 raw 任务
bal_acc 均值只有 0.5426，9 名里 3 名低于 chance（S21 = 0.325）—— 解码器无功效时
1 pp 任务非劣门不可解释，这条"失败"量的是仪器不是方法。

## 解码步骤

- 8--30 Hz 四阶 Butterworth 零相位带通（`sosfiltfilt`），只保留感觉运动节律。
- CSP（Ramoser et al. 2000）：解 `Sigma_1 v = lambda (Sigma_1 + Sigma_2) v`，
  取两端各 3 对滤波器共 6 个分量，最大化两类方差比。
- log 方差特征 + StandardScaler + LDA，分层 5 折。
- **CSP 只在训练折内拟合**：滤波器见到测试折标签就会让纯噪声也解出高准确率。
"""

from __future__ import annotations

import numpy as np

from src.thresholds import value
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..utils.covariance import regularize

BAND_HZ = (8.0, 30.0)
N_CSP_PAIRS = 3
FILTER_ORDER = 4


def bandpass_epochs(
    epochs: np.ndarray, sfreq: float, band: tuple[float, float] = BAND_HZ
) -> np.ndarray:
    """零相位带通。滤波不看标签，因此放在 CV 外不构成泄漏。"""
    low, high = band
    if not np.isfinite(sfreq) or sfreq <= 2.0 * high:
        raise ValueError("sfreq must exceed twice the upper band edge")
    sos = butter(FILTER_ORDER, (low, high), btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, np.asarray(epochs, dtype=np.float64), axis=-1)


def _class_covariance(epochs: np.ndarray) -> np.ndarray:
    """按迹归一化后平均的类内协方差（Ramoser 口径，抑制单试次幅度差异）。"""
    total = None
    for epoch in epochs:
        covariance = epoch @ epoch.T
        trace = float(np.trace(covariance))
        if not np.isfinite(trace) or trace <= 0.0:
            continue
        normalized = covariance / trace
        total = normalized if total is None else total + normalized
    if total is None:
        raise ValueError("no usable epoch for class covariance")
    return total / len(epochs)


def csp_filters(
    epochs: np.ndarray,
    labels: np.ndarray,
    n_pairs: int = N_CSP_PAIRS,
    regularization: float = value("gevd_regularization"),
) -> np.ndarray:
    """两类 CSP 滤波器 (2*n_pairs, n_ch)，行向量。"""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("CSP requires exactly two classes")
    n_channels = epochs.shape[1]
    if not 1 <= 2 * n_pairs <= n_channels:
        raise ValueError("n_pairs must leave the montage dimension intact")
    first = _class_covariance(epochs[labels == classes[0]])
    second = _class_covariance(epochs[labels == classes[1]])
    _, eigenvectors = eigh(
        regularize(first, regularization),
        regularize(first + second, regularization),
    )
    selected = np.concatenate(
        (np.arange(n_pairs), np.arange(n_channels - n_pairs, n_channels))
    )
    return eigenvectors[:, selected].T


def _log_variance(epochs: np.ndarray, filters: np.ndarray) -> np.ndarray:
    projected = np.einsum("fc,nct->nft", filters, epochs)
    variance = projected.var(axis=2)
    return np.log(variance + 1e-12)


def csp_lda_bal_acc(
    epochs: np.ndarray,
    labels: np.ndarray,
    sfreq: float,
    n_splits: int = 5,
    random_state: int = 0,
    n_pairs: int = N_CSP_PAIRS,
    band: tuple[float, float] = BAND_HZ,
) -> float:
    """带限 CSP + LDA 的任务解码平衡准确率。不可评估时返回 nan。"""
    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2 or counts.min() < n_splits:
        return float("nan")
    filtered = bandpass_epochs(epochs, sfreq, band)
    usable_pairs = min(n_pairs, epochs.shape[1] // 2)
    if usable_pairs < 1:
        return float("nan")

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    scores = []
    for train_index, test_index in splitter.split(filtered, labels):
        filters = csp_filters(
            filtered[train_index], labels[train_index], n_pairs=usable_pairs
        )
        train_features = _log_variance(filtered[train_index], filters)
        test_features = _log_variance(filtered[test_index], filters)
        classifier = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        classifier.fit(train_features, labels[train_index])
        scores.append(
            balanced_accuracy_score(
                labels[test_index], classifier.predict(test_features)
            )
        )
    return float(np.mean(scores))
