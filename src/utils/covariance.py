"""协方差估计工具。

只依赖 numpy / scipy / sklearn。所有函数返回新数组，不原地修改输入
（遵循 immutability 约定）。
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import ledoit_wolf


def _stack_epochs(epochs: np.ndarray) -> np.ndarray:
    """(n_epochs, n_ch, n_times) -> (n_ch, n_epochs*n_times)。"""
    if epochs.ndim == 2:  # 单 epoch (n_ch, n_times)
        return epochs
    n_ep, n_ch, n_t = epochs.shape
    # 转成 (n_ch, n_ep*n_t)，通道在前
    return np.transpose(epochs, (1, 0, 2)).reshape(n_ch, n_ep * n_t)


def shrinkage_cov(epochs: np.ndarray, assume_centered: bool = False) -> np.ndarray:
    """Ledoit-Wolf 收缩协方差。

    epochs: (n_epochs, n_ch, n_times) 或 (n_ch, n_times)。
    返回 (n_ch, n_ch) 正定协方差矩阵。
    """
    x = _stack_epochs(np.asarray(epochs, dtype=np.float64))  # (n_ch, n_samples)
    # ledoit_wolf 期望样本在行、特征在列 => 转成 (n_samples, n_ch)
    cov, _ = ledoit_wolf(x.T, assume_centered=assume_centered)
    return cov


def class_conditional_cov(epochs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """类条件（判别）协方差：各类协方差按样本数加权求和。

    用作任务判别子空间 Sigma_task 的稳健代理。
    epochs: (n_epochs, n_ch, n_times); labels: (n_epochs,)。
    """
    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels)
    n_ch = epochs.shape[1]
    acc = np.zeros((n_ch, n_ch), dtype=np.float64)
    total = 0
    for c in np.unique(labels):
        sel = epochs[labels == c]
        cov = shrinkage_cov(sel)
        acc += cov * len(sel)
        total += len(sel)
    return acc / max(total, 1)


def cov_from_segments(
    raw: np.ndarray, seg_mask: np.ndarray, min_samples: int = 32
) -> np.ndarray:
    """从被布尔掩码选中的连续时间样本估计协方差。

    raw: (n_ch, n_times); seg_mask: (n_times,) 布尔（True=眼动事件区间）。
    用于从 privileged 眼动/EOG 标注区间估计 Sigma_ocular。
    """
    raw = np.asarray(raw, dtype=np.float64)
    seg_mask = np.asarray(seg_mask, dtype=bool)
    x = raw[:, seg_mask]
    if x.shape[1] < min_samples:
        raise ValueError(
            f"眼动事件样本过少 ({x.shape[1]} < {min_samples})，无法稳健估计协方差"
        )
    cov, _ = ledoit_wolf(x.T)
    return cov


def regularize(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """对角加载，保证正定。"""
    cov = np.asarray(cov, dtype=np.float64)
    return cov + eps * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
