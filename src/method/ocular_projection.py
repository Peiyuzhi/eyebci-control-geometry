"""Privileged Ocular Projection (POP) —— 本方向的核心方法。

思想（对应 RQ Brief §3/§5）：
- 训练时用 *privileged* 眼动/EOG 事件区间估计眼动噪声协方差 Sigma_ocular；
- 用任务判别区间估计任务协方差 Sigma_task；
- 解广义特征值问题  Sigma_ocular v = lambda * Sigma_task v ；
  lambda 大 = 该空间方向"眼动能量 / 任务能量"比高 => 眼动主导分量；
- 去掉眼动主导子空间，回投到传感器空间得到 X_clean（仍是 C 通道 EEG）；
- 部署（transform）只吃 EEG，不需要任何眼动输入 —— 这就是"特权信息"设定。

只依赖 numpy / scipy / (utils.covariance)。不依赖深度学习。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.thresholds import value
from scipy.linalg import eigh

from ..utils.covariance import class_conditional_cov, regularize, shrinkage_cov


@dataclass
class OcularProjection:
    """DSS 式眼动清洗投影。

    参数
    ----
    n_remove : int | None
        去掉的眼动主导分量数。None 时用 ratio_threshold 自动选。
    ratio_threshold : float
        自动选分量时的广义特征值阈值（lambda >= 阈值判为眼动分量）。
    reg : float
        协方差对角加载系数。
    """

    n_remove: int | None = None
    ratio_threshold: float = 3.0
    reg: float = value("gevd_regularization")

    # 拟合后属性
    filters_: np.ndarray = field(default=None, repr=False)  # V, (C, C) 列为滤波器
    patterns_: np.ndarray = field(default=None, repr=False)  # A = Sigma_t V, (C, C)
    eigvals_: np.ndarray = field(default=None, repr=False)  # 降序 lambda
    ocular_idx_: np.ndarray = field(default=None, repr=False)  # 被去除的分量下标

    def fit(
        self,
        task_epochs: np.ndarray,
        ocular_cov: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> "OcularProjection":
        """
        task_epochs : (n_epochs, n_ch, n_times) 任务区间 EEG。
        ocular_cov  : (n_ch, n_ch) 由 privileged 眼动/EOG 区间估计的眼动协方差。
        labels      : (n_epochs,) 有则用类条件协方差作 Sigma_task，否则用总协方差。
        """
        task_epochs = np.asarray(task_epochs, dtype=np.float64)
        if labels is not None:
            sigma_t = class_conditional_cov(task_epochs, labels)
        else:
            sigma_t = shrinkage_cov(task_epochs)
        sigma_o = np.asarray(ocular_cov, dtype=np.float64)

        sigma_t = regularize(sigma_t, self.reg)
        sigma_o = regularize(sigma_o, self.reg)

        # 广义特征分解: sigma_o v = lambda sigma_t v ; v 满足 v^T sigma_t v = I
        eigvals, eigvecs = eigh(sigma_o, sigma_t)
        order = np.argsort(eigvals)[::-1]  # 降序：眼动主导在前
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        self.filters_ = eigvecs  # V, 列为滤波器
        self.patterns_ = sigma_t @ eigvecs  # A = (V^T)^{-1} = sigma_t V
        self.eigvals_ = eigvals

        if self.n_remove is not None:
            k = int(self.n_remove)
        else:
            k = int(np.sum(eigvals >= self.ratio_threshold))
        k = max(0, min(k, eigvecs.shape[1] - 1))  # 至少留 1 个分量
        self.ocular_idx_ = np.arange(k)
        return self

    def transform(self, epochs: np.ndarray) -> np.ndarray:
        """去掉眼动主导子空间，回投到传感器空间。仅用 EEG。

        epochs: (n_epochs, n_ch, n_times) 或 (n_ch, n_times)。
        返回同形状的清洗后 EEG。
        """
        if self.filters_ is None:
            raise RuntimeError("必须先 fit")
        single = epochs.ndim == 2
        x = np.asarray(epochs, dtype=np.float64)
        if single:
            x = x[None]

        keep = np.setdiff1d(np.arange(self.filters_.shape[1]), self.ocular_idx_)
        v_keep = self.filters_[:, keep]  # (C, k')
        a_keep = self.patterns_[:, keep]  # (C, k')
        # X_clean = A_keep @ (V_keep^T @ X)
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            sources = v_keep.T @ x[i]  # (k', T)
            out[i] = a_keep @ sources  # (C, T)
        return out[0] if single else out

    def fit_transform(self, task_epochs, ocular_cov, labels=None):
        return self.fit(task_epochs, ocular_cov, labels).transform(task_epochs)
