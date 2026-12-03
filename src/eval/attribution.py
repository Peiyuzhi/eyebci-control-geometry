"""matched attribution 的统计口径。"""

from __future__ import annotations

import numpy as np

from src.thresholds import value
from scipy.stats import ttest_1samp, wilcoxon


def directionless_auroc(auroc: float) -> float:
    """把二分类标签反号后的可解码性折回 0.5--1.0。"""
    value = float(auroc)
    if not np.isfinite(value):
        return float("nan")
    if not 0.0 <= value <= 1.0:
        raise ValueError("AUROC must be within [0, 1]")
    return max(value, 1.0 - value)


def subject_cluster_inference(
    differences: np.ndarray,
    *,
    seed: int,
    n_resamples: int = value("bootstrap_resamples"),
) -> dict:
    """以 subject 为唯一重采样单位计算成对差值推断。"""
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("at least two finite subject differences are required")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_resamples, len(values)), replace=True)
    mean_bootstrap = np.mean(samples, axis=1)
    median_bootstrap = np.median(samples, axis=1)
    if np.all(values == 0.0):
        p_greater = 1.0
    else:
        p_greater = float(
            wilcoxon(values, alternative="greater", zero_method="wilcox").pvalue
        )
    return {
        "n": int(len(values)),
        "n_zero": int(np.sum(values == 0.0)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "mean_ci95": [
            float(value) for value in np.percentile(mean_bootstrap, (2.5, 97.5))
        ],
        "median_ci95": [
            float(value) for value in np.percentile(median_bootstrap, (2.5, 97.5))
        ],
        "wilcoxon_greater_p": p_greater,
        "bootstrap_seed": int(seed),
        "bootstrap_resamples": int(n_resamples),
    }


def task_noninferiority(
    task_differences: np.ndarray,
    *,
    margin: float,
    seed: int,
    n_resamples: int = value("bootstrap_resamples"),
) -> dict:
    """检验 cleaned-minus-raw task 差值是否非劣于 ``-margin``。"""
    if not np.isfinite(margin) or margin <= 0.0:
        raise ValueError("margin must be positive")
    inference = subject_cluster_inference(
        task_differences,
        seed=seed,
        n_resamples=n_resamples,
    )
    values = np.asarray(task_differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    lower_test = ttest_1samp(values, -margin, alternative="greater")
    upper_test = ttest_1samp(values, margin, alternative="less")
    p_lower = float(lower_test.pvalue)
    p_upper = float(upper_test.pvalue)
    lower_bound = float(inference["mean_ci95"][0])
    return {
        **inference,
        "margin": float(margin),
        "noninferiority_p": p_lower,
        "noninferiority_pass": bool(lower_bound > -margin and p_lower < value("retention_alpha")),
        "tost_lower_p": p_lower,
        "tost_upper_p": p_upper,
        "tost_p": max(p_lower, p_upper),
        "equivalence_pass": bool(p_lower < value("retention_alpha") and p_upper < value("retention_alpha")),
    }
