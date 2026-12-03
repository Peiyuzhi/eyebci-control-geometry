"""共享任务协方差与固定秩的 matched-arm GEVD。"""

from __future__ import annotations

import numpy as np

from src.thresholds import value
from scipy.linalg import eigh

from ..utils.covariance import regularize
from .ocular_projection import OcularProjection


def fit_matched_projections(
    ocular_covariances: dict[str, np.ndarray],
    task_covariance: np.ndarray,
    *,
    n_remove: int,
    regularization: float = value("gevd_regularization"),
) -> dict[str, OcularProjection]:
    """仅替换 ``Sigma_ocular``，其余 GEVD 与重构协议完全共享。"""
    if not ocular_covariances:
        raise ValueError("at least one ocular covariance is required")
    sigma_task = np.asarray(task_covariance, dtype=np.float64)
    if sigma_task.ndim != 2 or sigma_task.shape[0] != sigma_task.shape[1]:
        raise ValueError("task_covariance must be square")
    n_channels = sigma_task.shape[0]
    if not 0 <= n_remove < n_channels:
        raise ValueError("n_remove must leave at least one component")
    if regularization <= 0.0:
        raise ValueError("regularization must be positive")

    sigma_task_regularized = regularize(sigma_task, regularization)
    fitted = {}
    for name, covariance in ocular_covariances.items():
        sigma_ocular = np.asarray(covariance, dtype=np.float64)
        if sigma_ocular.shape != sigma_task.shape:
            raise ValueError(f"{name} covariance shape does not match task covariance")
        eigenvalues, eigenvectors = eigh(
            regularize(sigma_ocular, regularization),
            sigma_task_regularized,
        )
        order = np.argsort(eigenvalues)[::-1]
        model = OcularProjection(n_remove=n_remove, reg=regularization)
        model.filters_ = eigenvectors[:, order]
        model.patterns_ = sigma_task_regularized @ model.filters_
        model.eigvals_ = eigenvalues[order]
        model.ocular_idx_ = np.arange(n_remove)
        fitted[name] = model
    return fitted
