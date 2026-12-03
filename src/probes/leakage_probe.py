"""眼动泄漏探针（对应 RQ Brief §8 泄漏抑制轴）。

核心思想：清洗后的 EEG 里若还能被分类器反解出眼动属性（眨眼/注视/扫视），
说明眼动信息仍在"泄漏"。探针性能 **越低越好**。

用交叉验证的 balanced accuracy 与 AUROC 量化。只依赖 numpy / sklearn。
"""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logvar_features(epochs: np.ndarray) -> np.ndarray:
    """每通道对数方差特征 (n_epochs, n_ch)。空间滤波类方法的标准特征。"""
    epochs = np.asarray(epochs, dtype=np.float64)
    var = epochs.var(axis=2)  # (n_ep, n_ch)
    return np.log(var + 1e-12)


def probe_leakage(
    clean_epochs: np.ndarray,
    ocular_label: np.ndarray,
    n_splits: int = 5,
    random_state: int = 0,
) -> dict:
    """从清洗后 EEG 反解眼动属性的探针。

    clean_epochs: (n_epochs, n_ch, n_times) 清洗后 EEG。
    ocular_label: (n_epochs,) 眼动属性标签（如 眨眼=1/无=0，或注视区）。
    返回 {'bal_acc', 'auroc', 'chance'}；bal_acc/auroc 越接近 chance 越好。
    """
    X = logvar_features(clean_epochs)
    y = np.asarray(ocular_label)
    classes, counts = np.unique(y, return_counts=True)
    chance = 1.0 / len(classes)

    # ⚠️ 少数类样本数 < n_splits 时 StratifiedKFold.split() 抛 ValueError，
    # 且它在任何 try 之外抛 -> 会杀死整个调用脚本（实测两次：LOPO 在 ME fold 上整体崩溃）。
    # 该被试的探针不可评估，返回 nan 由上层过滤，而不是让全局挂掉。
    if len(classes) < 2 or counts.min() < n_splits:
        return {"bal_acc": float("nan"), "auroc": float("nan"), "chance": float(chance)}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accs, aucs = [], []
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(balanced_accuracy_score(y[te], pred))
        if len(classes) == 2:
            try:
                score = clf.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y[te], score))
            except Exception:
                aucs.append(np.nan)
    return {
        "bal_acc": float(np.mean(accs)),
        "auroc": float(np.nanmean(aucs)) if aucs else float("nan"),
        "chance": float(chance),
    }
