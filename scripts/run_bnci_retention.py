#!/usr/bin/env python3
"""Evaluate motor-imagery task retention on BNCI 2014-001."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.thresholds import value
from src.eval.attribution import task_noninferiority  # noqa: E402
from src.eval.task_decoder import bandpass_epochs, csp_filters  # noqa: E402
from src.method.random_projection import fixed_rank_random_projection  # noqa: E402
from src.utils.covariance import class_conditional_cov, regularize  # noqa: E402

PLAN_HASH = "0ae93901d55d66c0872ea9cf7bdd84e8993b42857bebeb004e0043f1680bafa7"
DATA_ROOT = Path(os.environ.get("BNCI_DATA_ROOT", "data/bnci"))
SUBJECTS = tuple(f"A{index:02d}" for index in range(1, 10))
PINNED = {
    "A01T.mat": "054f02e70cf9c4ada1517e9b9864f45407939c1062c6793516585c6f511d0325",
    "A01E.mat": "53d415f39c3d7b0c88b894d7b08d99bcdfe855ede63831d3691af1a45607fb62",
}

N_EEG = 22
N_EOG = 3
FS_EXPECTED = 250.0
CUE_OFFSET_S = value("bnci_cue_offset_s")
WINDOW_S = tuple(value("bnci_window_s"))
BAND_HZ = tuple(value("bnci_decoder_band_hz"))
N_CSP_PAIRS = value("bnci_csp_pairs")
EOG_THRESHOLD_ROBUST_SD = value("bnci_ocular_robust_sd")
NI_MARGIN = value("bnci_noninferiority_margin")
BOOTSTRAP_SEED = value("bootstrap_seed")
BOOTSTRAP_RESAMPLES = value("bootstrap_resamples")
BASE_SEED = value("event_seed_first")
CHANCE = value("bnci_chance")


SELECTED_K = max(value("k_minimum"), int(round(value("k_numerator") * N_EEG / value("k_denominator"))))
ARMS = (
    "raw",
    "eog_regression",
    "eog_calibration_projection",
    f"random_rank{SELECTED_K}",
)
CODE_DEPENDENCIES = (
    "scripts/run_bnci_retention.py",
    "src/eval/attribution.py",
    "src/eval/task_decoder.py",
    "src/method/random_projection.py",
    "src/utils/covariance.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest() -> dict:
    """在读取任何终点之前，对 18 个 MAT 逐个写 manifest 与单文件 hash。"""
    manifest = {}
    for subject in SUBJECTS:
        for session in ("T", "E"):
            name = f"{subject}{session}.mat"
            path = DATA_ROOT / name
            if not path.is_file():
                raise FileNotFoundError(f"missing BNCI file: {path}")
            digest = _sha256(path)
            if name in PINNED and digest != PINNED[name]:
                raise ValueError(f"{name} sha256 does not match the frozen PLAN pin")
            manifest[name] = {"bytes": path.stat().st_size, "sha256": digest}
    return manifest


def load_session(path: Path) -> dict:
    """读一个 session，返回连续 EEG/EOG 与 trial 切片。只用官方字段。"""
    payload = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    fs = None
    eeg_blocks, eog_blocks, epochs, labels = [], [], [], []
    dropped_nan = 0
    n_artifact = 0
    offset = 0
    lower = int(round((CUE_OFFSET_S + WINDOW_S[0]) * FS_EXPECTED))
    upper = int(round((CUE_OFFSET_S + WINDOW_S[1]) * FS_EXPECTED))
    for run in payload:
        trials = np.atleast_1d(run.trial)
        if trials.size == 0:  # runs 0-2 是眼动定标段，无 MI trial
            continue
        signal = np.asarray(run.X, dtype=np.float64)
        if signal.shape[1] != N_EEG + N_EOG:
            raise ValueError(f"unexpected channel count {signal.shape[1]}")
        fs = float(run.fs) if fs is None else fs
        if fs != FS_EXPECTED:
            raise ValueError(f"unexpected sampling rate {fs}")
        eeg = signal[:, :N_EEG].T
        eog = signal[:, N_EEG:].T
        y = np.atleast_1d(run.y).astype(int)
        # 官方 artifacts 标记只统计不剔除：本实验测的就是眼动清洗的效果，
        # 事前剔掉眼动污染试次等于把被测对象拿走。该选择预先写死。
        n_artifact += int(np.sum(np.atleast_1d(run.artifacts)))
        for start, label in zip(np.asarray(trials, dtype=int), y, strict=True):
            a, b = start + lower, start + upper
            if b > eeg.shape[1]:
                dropped_nan += 1
                continue
            window_eeg = eeg[:, a:b]
            window_eog = eog[:, a:b]
            if not np.all(np.isfinite(window_eeg)) or not np.all(
                np.isfinite(window_eog)
            ):
                dropped_nan += 1
                continue
            epochs.append((offset + a, offset + b, label))
            labels.append(label)
        eeg_blocks.append(eeg)
        eog_blocks.append(eog)
        offset += eeg.shape[1]
    if not eeg_blocks:
        raise ValueError(f"no motor-imagery run found in {path}")
    return {
        "eeg": np.concatenate(eeg_blocks, axis=1),
        "eog": np.concatenate(eog_blocks, axis=1),
        "slices": epochs,
        "labels": np.asarray(labels, dtype=int),
        "fs": fs,
        "dropped_trials": dropped_nan,
        "n_artifact_flagged": n_artifact,
    }


def _cut(session: dict) -> tuple[np.ndarray, np.ndarray]:
    eeg = np.stack([session["eeg"][:, a:b] for a, b, _ in session["slices"]])
    eog = np.stack([session["eog"][:, a:b] for a, b, _ in session["slices"]])
    return eeg, eog


def _eog_regression_matrix(eeg: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """多元最小二乘：B = (X_eeg X_eog^T)(X_eog X_eog^T)^-1。只在 T 上估。"""
    gram = eog @ eog.T
    return (eeg @ eog.T) @ np.linalg.pinv(gram)


def _ocular_mask(eog: np.ndarray) -> np.ndarray:
    """任一 EOG 通道绝对值超过其稳健 SD 的固定倍数 -> 眼动样本（阈值预先写死）。"""
    median = np.median(eog, axis=1, keepdims=True)
    mad = np.median(np.abs(eog - median), axis=1, keepdims=True)
    robust_sd = 1.4826 * mad
    robust_sd[robust_sd <= 0] = np.inf
    return np.any(np.abs(eog - median) > EOG_THRESHOLD_ROBUST_SD * robust_sd, axis=0)


def _calibration_projection(
    eeg: np.ndarray, mask: np.ndarray, train_epochs: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    if int(mask.sum()) < value("bnci_min_ocular_samples"):
        raise ValueError("too few ocular samples to estimate Sigma_ocular")
    selected = eeg[:, mask]
    sigma_ocular = np.cov(selected)
    sigma_ocular = sigma_ocular / float(np.trace(sigma_ocular))
    sigma_task = class_conditional_cov(train_epochs, labels)
    sigma_task = sigma_task / float(np.trace(sigma_task))
    eigenvalues, eigenvectors = eigh(
        regularize(sigma_ocular, value("gevd_regularization")), regularize(sigma_task, value("gevd_regularization"))
    )
    order = np.argsort(eigenvalues)[::-1]
    filters = eigenvectors[:, order]
    patterns = regularize(sigma_task, value("gevd_regularization")) @ filters
    keep = np.arange(SELECTED_K, filters.shape[1])
    return patterns[:, keep] @ filters[:, keep].T


def _ovr_csp_features(epochs: np.ndarray, filters: np.ndarray) -> np.ndarray:
    projected = np.einsum("fc,nct->nft", filters, epochs)
    return np.log(projected.var(axis=2) + 1e-12)


def _fit_ovr_csp(epochs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """one-vs-rest CSP：每个 OvR 子问题 3 对滤波器（v1.2d）。"""
    banks = []
    for target in np.unique(labels):
        binary = (labels == target).astype(int)
        banks.append(csp_filters(epochs, binary, n_pairs=N_CSP_PAIRS))
    return np.vstack(banks)


def _decode(train_epochs, train_labels, test_epochs, test_labels, fs) -> float:
    train_band = bandpass_epochs(train_epochs, fs, BAND_HZ)
    test_band = bandpass_epochs(test_epochs, fs, BAND_HZ)
    filters = _fit_ovr_csp(train_band, train_labels)
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    model.fit(_ovr_csp_features(train_band, filters), train_labels)
    predicted = model.predict(_ovr_csp_features(test_band, filters))
    return float(balanced_accuracy_score(test_labels, predicted))


def _subject(subject: str, index: int) -> dict:
    train = load_session(DATA_ROOT / f"{subject}T.mat")
    test = load_session(DATA_ROOT / f"{subject}E.mat")
    train_eeg, train_eog = _cut(train)
    test_eeg, test_eog = _cut(test)

    # 所有清洗算子只在 T 上估计
    beta = _eog_regression_matrix(train["eeg"], train["eog"])
    mask = _ocular_mask(train["eog"])
    projection = _calibration_projection(train["eeg"], mask, train_eeg, train["labels"])
    random_matrix = fixed_rank_random_projection(
        N_EEG, SELECTED_K, seed=BASE_SEED + index
    )

    def clean(arm, eeg, eog):
        if arm == "raw":
            return eeg
        if arm == "eog_regression":
            return eeg - np.einsum("ce,net->nct", beta, eog)
        matrix = projection if arm == "eog_calibration_projection" else random_matrix
        return np.einsum("ij,njt->nit", matrix, eeg)

    scores = {
        arm: _decode(
            clean(arm, train_eeg, train_eog),
            train["labels"],
            clean(arm, test_eeg, test_eog),
            test["labels"],
            train["fs"],
        )
        for arm in ARMS
    }
    return {
        "subject": subject,
        "n_train_trials": int(len(train["labels"])),
        "n_test_trials": int(len(test["labels"])),
        "dropped_trials_train": int(train["dropped_trials"]),
        "dropped_trials_test": int(test["dropped_trials"]),
        "ocular_sample_fraction_train": float(mask.mean()),
        "artifact_flagged_train": int(train["n_artifact_flagged"]),
        "artifact_flagged_test": int(test["n_artifact_flagged"]),
        "balanced_accuracy": scores,
        "cleaned_minus_raw": {
            arm: float(scores[arm] - scores["raw"]) for arm in ARMS if arm != "raw"
        },
    }


def run(out_path: Path) -> dict:
    started = time.time()
    project_root = Path(__file__).resolve().parents[1]
    manifest = build_manifest()  # 必须先于任何终点读取
    subjects = [_subject(name, index) for index, name in enumerate(SUBJECTS)]
    for record in subjects:
        print(f"{record['subject']} done: {record['balanced_accuracy']}", flush=True)

    retention = {}
    for arm in ARMS:
        if arm == "raw":
            continue
        differences = np.array([r["cleaned_minus_raw"][arm] for r in subjects])
        retention[arm] = task_noninferiority(
            differences,
            margin=NI_MARGIN,
            seed=BOOTSTRAP_SEED,
            n_resamples=BOOTSTRAP_RESAMPLES,
        )
    raw_scores = np.array([r["balanced_accuracy"]["raw"] for r in subjects])
    payload = {
        "schema_version": "bnci-retention-v1",
        "status": "EXTERNAL_TASK_RETENTION_REPLICATION_NOT_UNTOUCHED_CONFIRM",
        "plan_hash": PLAN_HASH,
        "plan_amend_sha256": None,
        "design": {
            "subjects": list(SUBJECTS),
            "arms": list(ARMS),
            "selected_k": SELECTED_K,
            "k_rule": "max(1, round(6*C/46)) with C=22",
            "band_hz": list(BAND_HZ),
            "window_s_after_cue": list(WINDOW_S),
            "cue_offset_s": CUE_OFFSET_S,
            "n_csp_pairs_per_ovr": N_CSP_PAIRS,
            "eog_threshold_robust_sd": EOG_THRESHOLD_ROBUST_SD,
            "noninferiority_margin": NI_MARGIN,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "train_session": "T",
            "test_session": "E",
            "chance_level": CHANCE,
            "artifact_trials_excluded": False,
            "artifact_policy": (
                "official artifact flags are counted but never dropped: removing "
                "ocular-contaminated trials would remove the object under test"
            ),
        },
        "per_subject": subjects,
        "raw_balanced_accuracy": {
            "mean": float(np.mean(raw_scores)),
            "min": float(np.min(raw_scores)),
            "max": float(np.max(raw_scores)),
            "n_above_chance": int(np.sum(raw_scores > CHANCE)),
        },
        "retention": retention,
        "gates": {
            arm: {
                "lower_ci95": retention[arm]["mean_ci95"][0],
                "noninferiority_p": retention[arm]["noninferiority_p"],
                "passed": retention[arm]["noninferiority_pass"],
            }
            for arm in retention
        },
        "runtime_seconds": round(time.time() - started, 1),
        "data_manifest": manifest,
        "provenance": {
            "code_sha256": {
                relative: _sha256(project_root / relative)
                for relative in CODE_DEPENDENCIES
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps(result["gates"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
