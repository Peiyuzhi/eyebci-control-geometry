"""Leakage probes with grouped cross-validation and structured null labels."""

from __future__ import annotations

import numpy as np

from src.thresholds import value
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.probes.leakage_probe import logvar_features


def _validated_probe_inputs(
    clean_epochs: np.ndarray,
    ocular_labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epochs = np.asarray(clean_epochs, dtype=np.float64)
    labels = np.asarray(ocular_labels)
    group_ids = np.asarray(groups)
    if epochs.ndim != 3:
        raise ValueError("clean_epochs must have shape (epochs, channels, times)")
    if labels.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("ocular_labels and groups must be one-dimensional")
    if len(epochs) != len(labels) or len(labels) != len(group_ids):
        raise ValueError("epochs, labels, and groups must have equal length")
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise ValueError("ocular_labels must contain binary values 0 and 1")
    unique_groups = np.unique(group_ids)
    if not 2 <= n_splits <= len(unique_groups):
        raise ValueError("n_splits must be between 2 and the number of groups")
    return epochs, labels, group_ids


def _grouped_probe_from_features(
    features: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_splits: int,
    random_state: int,
) -> dict:
    """Fit one grouped probe on already-computed, label-independent features."""
    splitter = GroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    scores = np.full(len(labels), np.nan, dtype=np.float64)
    predictions = np.full(len(labels), -1, dtype=np.int64)
    folds = []
    for train, test in splitter.split(features, labels, group_ids):
        if len(np.unique(labels[train])) != 2:
            raise ValueError("each train fold must contain both labels")
        train_groups = set(group_ids[train].tolist())
        test_groups = set(group_ids[test].tolist())
        model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        model.fit(features[train], labels[train])
        class_index = int(np.flatnonzero(model.classes_ == 1)[0])
        scores[test] = model.predict_proba(features[test])[:, class_index]
        predictions[test] = model.predict(features[test])
        folds.append(
            {
                "train_groups_disjoint_test": train_groups.isdisjoint(test_groups),
                "test_indices": [int(index) for index in test],
            }
        )
    if not np.all(np.isfinite(scores)) or np.any(predictions < 0):
        raise RuntimeError("grouped cross-validation did not score every epoch")
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "bal_acc": float(balanced_accuracy_score(labels, predictions)),
        "n_splits": int(n_splits),
        "folds": folds,
    }


def grouped_probe_auroc(
    clean_epochs: np.ndarray,
    ocular_labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 0,
) -> dict:
    """Evaluate a binary leakage probe without crossing group boundaries.

    The returned AUROC keeps the declared label direction. It is never folded
    with ``max(AUC, 1-AUC)``.
    """
    epochs, labels, group_ids = _validated_probe_inputs(
        clean_epochs,
        ocular_labels,
        groups,
        n_splits,
    )
    features = logvar_features(epochs)
    # 折叠只依赖 group 与 seed，确保观测标签和经验零标签共享测试组。
    return _grouped_probe_from_features(
        features,
        labels,
        group_ids,
        n_splits=n_splits,
        random_state=random_state,
    )


def circular_shift_labels_within_sessions(
    labels: np.ndarray,
    sessions: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circularly shift labels independently inside each session."""
    values = np.asarray(labels)
    session_ids = np.asarray(sessions)
    if values.ndim != 1 or session_ids.ndim != 1:
        raise ValueError("labels and sessions must be one-dimensional")
    if len(values) != len(session_ids):
        raise ValueError("labels and sessions must have equal length")
    shifted = np.empty_like(values)
    for session in np.unique(session_ids):
        indices = np.flatnonzero(session_ids == session)
        if len(indices) < 2:
            raise ValueError("each session must contain at least two epochs")
        # 非零移位保留该 session 的阳性数与时间自相关形状。
        offset = int(rng.integers(1, len(indices)))
        shifted[indices] = np.roll(values[indices], offset)
    return shifted


def empirical_null_probe(
    clean_epochs: np.ndarray,
    ocular_labels: np.ndarray,
    groups: np.ndarray,
    sessions: np.ndarray,
    *,
    n_splits: int = 5,
    n_permutations: int = value("probe_null_permutations"),
    seed: int,
    fold_seed: int | None = None,
) -> dict:
    """Calibrate grouped AUROC with session-preserving label shifts."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    resolved_fold_seed = seed if fold_seed is None else fold_seed
    epochs, labels, group_ids = _validated_probe_inputs(
        clean_epochs,
        ocular_labels,
        groups,
        n_splits,
    )
    features = logvar_features(epochs)
    observed = _grouped_probe_from_features(
        features,
        labels,
        group_ids,
        n_splits=n_splits,
        random_state=resolved_fold_seed,
    )
    rng = np.random.default_rng(seed)
    null_aurocs = []
    for _ in range(n_permutations):
        shifted = circular_shift_labels_within_sessions(
            ocular_labels,
            sessions,
            rng,
        )
        null_aurocs.append(
            _grouped_probe_from_features(
                features,
                shifted,
                group_ids,
                n_splits=n_splits,
                random_state=resolved_fold_seed,
            )["auroc"]
        )
    null = np.asarray(null_aurocs, dtype=np.float64)
    null_median = float(np.median(null))
    return {
        "observed_auroc": float(observed["auroc"]),
        "null_median": null_median,
        "null_ci95": [float(value) for value in np.percentile(null, (2.5, 97.5))],
        "auroc_excess": float(observed["auroc"] - null_median),
        "null_aurocs": [float(value) for value in null],
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "fold_seed": int(resolved_fold_seed),
        "fold_test_indices": [fold["test_indices"] for fold in observed["folds"]],
    }
