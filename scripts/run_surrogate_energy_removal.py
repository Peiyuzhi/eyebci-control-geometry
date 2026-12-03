#!/usr/bin/env python3
"""Estimate session-wide frontopolar ocular-locked energy retained by each cleaning arm."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.thresholds import value
from src.data.ocular_supervision import derive_session_seed, detect_eog_event_times
from src.data.session import load_session
from src.data.subject import derive_shared_good_channels
from src.method.ocular_cov import blink_cov
from src.method.random_projection import fixed_rank_random_projection


def _load_frozen_runner():
    """加载计数匹配分析的常量与开发集拟合函数。"""
    path = Path(__file__).resolve().with_name("run_eyebci_shared_audit.py")
    spec = importlib.util.spec_from_file_location("eyebci_r0011_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R0011 = _load_frozen_runner()

FRONTOPOLAR = ("Fp1", "Fpz", "AF3", "AF4")
HALF_WINDOW_S = value("half_window_s")
PLAN_AMEND_SHA256 = "4e4a385e7865d26d8ca27f9a93a3e0574882d3e14f98d9039c8faf5ba0007ccf"
SCHEMA_VERSION = "eyebci-surrogate-energy-v1"
R0011_METRICS = (
    Path(__file__).resolve().parents[1] / "figure_data/eye_matched.json"
)
CODE_DEPENDENCIES = ("scripts/run_surrogate_energy_removal.py",) + R0011.CODE_DEPENDENCIES

HYPOTHESES = (
    ("H1", "uniform", "guarded", "negative", True),
    ("H2", "guarded", "random_rank6", "positive", False),
    ("H3", "independent_eog", "uniform", "negative", True),
)
DIRECTION_AGREEMENT_MIN = value("eye_energy_direction_min")
FAMILY_ALPHA = value("eye_energy_family_alpha")


def _r0011_included_sessions() -> dict[str, tuple[str, ...]]:
    """从存档读取计数匹配分析实际纳入的记录时段（amendment v1.3a）。"""
    records = json.loads(R0011_METRICS.read_text())["seed_records"]
    per_subject: dict[str, set[tuple[str, ...]]] = {}
    for record in records:
        for subject in record["subjects"]:
            per_subject.setdefault(subject["subject"], set()).add(
                tuple(subject["included_sessions"])
            )
    resolved = {}
    for name, variants in per_subject.items():
        if len(variants) != 1:
            raise RuntimeError(f"{name} 的 session 集合在 20 个 seed 上不唯一：{variants}")
        resolved[name] = next(iter(variants))
    return resolved


def _true_ocular_covariance(
    subject_dir: Path,
    channels: np.ndarray,
    included_sessions: tuple[str, ...],
) -> tuple[np.ndarray, int, dict[str, int]]:
    """Σ_true(subject)：HEO ∪ Fp1 事件 ±0.2 s 的片段协方差，按片段数加权聚合。"""
    session_paths = [
        path
        for path in sorted(subject_dir.glob("*.npz"))
        if path.stem in set(included_sessions)
    ]
    found = tuple(path.stem for path in session_paths)
    if found != tuple(sorted(included_sessions)):
        raise RuntimeError(
            f"{subject_dir.name} 的 session 集合与存档不一致：{found} vs {included_sessions}"
        )
    total = None
    segments = 0
    per_session = {}
    for path in session_paths:
        session = load_session(path)
        names = [str(name) for name in session.ch_names]
        index = {name: position for position, name in enumerate(names)}
        keep = np.array([index[str(name)] for name in channels], dtype=int)
        events = np.sort(
            np.concatenate(
                (
                    detect_eog_event_times(session.heo, session.sfreq),
                    np.asarray(session.blink_t, dtype=np.float64).ravel(),
                )
            )
        )
        covariance, count = blink_cov(
            session.X.astype(np.float64)[keep],
            session.sfreq,
            events,
            half_win_s=HALF_WINDOW_S,
        )
        if count == 0:
            raise RuntimeError(f"{subject_dir.name}/{path.stem} 没有可用的真实眼动事件片段")
        weighted = covariance * count
        total = weighted if total is None else total + weighted
        segments += count
        per_session[path.stem] = int(count)
    return total / segments, segments, per_session


def _arm_matrices(models: dict, n_channels: int, event_seed: int) -> dict[str, np.ndarray]:
    """把每个臂的变换写成通道空间的一个矩阵 M（raw 为单位阵）。"""
    matrices = {"raw": np.eye(n_channels)}
    for arm in R0011.EVENT_ARMS:
        model = models[arm]
        keep = np.setdiff1d(np.arange(model.filters_.shape[1]), model.ocular_idx_)
        matrices[arm] = model.patterns_[:, keep] @ model.filters_[:, keep].T
    matrices["random_rank6"] = fixed_rank_random_projection(
        n_channels,
        R0011.SELECTED_K,
        seed=derive_session_seed(event_seed, "random_rank6"),
    )
    return matrices


def _rho(matrix: np.ndarray, sigma_true: np.ndarray, frontopolar: np.ndarray) -> float:
    """额极眼源能量的保留比：变换后 / 原始，同一组事件窗。"""
    transformed = matrix @ sigma_true @ matrix.T
    numerator = float(np.trace(transformed[np.ix_(frontopolar, frontopolar)]))
    denominator = float(np.trace(sigma_true[np.ix_(frontopolar, frontopolar)]))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise RuntimeError("额极原始能量必须为有限正数")
    return numerator / denominator


def _seed_task(
    event_seed: int,
    development_paths: list[Path],
    channels: np.ndarray,
    sigma_true: dict[str, np.ndarray],
    frontopolar: np.ndarray,
) -> tuple[int, dict[str, dict[str, float]], dict[str, str]]:
    models, diagnostics = R0011._fit_seed_models(development_paths, channels, event_seed)
    matrices = _arm_matrices(models, len(channels), event_seed)
    values = {
        subject: {
            arm: _rho(matrices[arm], sigma, frontopolar)
            for arm in R0011.EVALUATION_ARMS
        }
        for subject, sigma in sigma_true.items()
    }
    return event_seed, values, diagnostics["filter_sha256"]


def _bootstrap(differences: np.ndarray) -> dict:
    """Participant bootstrap for the mean, percentile interval and two-sided p value."""
    rng = np.random.default_rng(R0011.BOOTSTRAP_SEED)
    n = len(differences)
    draws = rng.integers(0, n, size=(R0011.BOOTSTRAP_RESAMPLES, n))
    means = differences[draws].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    below = float(np.mean(means <= 0.0))
    above = float(np.mean(means >= 0.0))
    p_value = max(2.0 * min(below, above), 1.0 / (R0011.BOOTSTRAP_RESAMPLES + 1))
    return {
        "mean": float(np.mean(differences)),
        "median": float(np.median(differences)),
        "ci95": [float(lower), float(upper)],
        "p_two_sided": float(min(p_value, 1.0)),
        "n": int(n),
        "n_negative": int(np.sum(differences < 0.0)),
        "n_positive": int(np.sum(differences > 0.0)),
    }


def _holm(p_values: dict[str, float], alpha: float) -> dict[str, dict]:
    order = sorted(p_values, key=lambda name: p_values[name])
    total = len(order)
    adjusted = {}
    running = 0.0
    for rank, name in enumerate(order):
        value = min(1.0, (total - rank) * p_values[name])
        running = max(running, value)
        adjusted[name] = {
            "p_raw": p_values[name],
            "p_holm": running,
            "rejected": running < alpha,
        }
    return adjusted


def _verdict(stats: dict, direction: str, needs_agreement: bool, rejected: bool) -> str:
    """Evaluate the prespecified three-way decision."""
    lower, upper = stats["ci95"]
    agreement = stats["n_negative"] if direction == "negative" else stats["n_positive"]
    supports = upper < 0.0 if direction == "negative" else lower > 0.0
    refutes = lower > 0.0 if direction == "negative" else upper < 0.0
    if supports and rejected and (not needs_agreement or agreement >= DIRECTION_AGREEMENT_MIN):
        return "支持"
    if refutes:
        return "否定"
    return "无结论"


def run(out_path: Path, workers: int) -> dict:
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    started = time.time()
    data_root = Path(os.environ.get("EYEBCI_DERIVED_ROOT", "data/derived"))
    development_paths = R0011._subject_paths(data_root / "MI", R0011.DEVELOPMENT_SUBJECTS)
    audit_paths = R0011._subject_paths(data_root / "ME", R0011.AUDIT_SUBJECTS)
    pinned = R0011._pin_npz_inputs(development_paths + audit_paths)

    channels = derive_shared_good_channels(development_paths)
    names = [str(name) for name in channels]
    missing = [name for name in FRONTOPOLAR if name not in names]
    if missing:
        raise RuntimeError(f"额极通道不在共享蒙太奇里，禁止替换：{missing}")
    frontopolar = np.array([names.index(name) for name in FRONTOPOLAR], dtype=int)

    included = _r0011_included_sessions()
    sigma_true = {}
    segments = {}
    session_counts = {}
    for path in audit_paths:
        covariance, count, per_session = _true_ocular_covariance(
            path, channels, included[path.name]
        )
        sigma_true[path.name] = covariance
        segments[path.name] = count
        session_counts[path.name] = per_session
    print(f"Σ_true 已就绪：{len(sigma_true)} 名被试，耗时 {time.time() - started:.1f} s", flush=True)

    per_seed = {}
    filter_hashes = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _seed_task, seed, development_paths, channels, sigma_true, frontopolar
            )
            for seed in R0011.EVENT_SEEDS
        ]
        for done, future in enumerate(futures, 1):
            seed, values, hashes = future.result()
            per_seed[seed] = values
            filter_hashes[str(seed)] = hashes
            print(f"seed {done:02d}/{len(R0011.EVENT_SEEDS)} ({seed}) 完成", flush=True)

    if sorted(per_seed) != sorted(R0011.EVENT_SEEDS):
        raise RuntimeError("seed 集合与存档不一致")

    subjects = list(R0011.AUDIT_SUBJECTS)
    rho = {
        subject: {
            arm: float(np.mean([per_seed[seed][subject][arm] for seed in R0011.EVENT_SEEDS]))
            for arm in R0011.EVALUATION_ARMS
        }
        for subject in subjects
    }
    for subject in subjects:
        for seed in R0011.EVENT_SEEDS:
            deviation = abs(per_seed[seed][subject]["raw"] - 1.0)
            if deviation > 1e-9:
                raise RuntimeError(f"raw 哨兵失败：{subject} seed {seed} 偏离 {deviation:.3e}")

    hypotheses = {}
    raw_p = {}
    for name, left, right, direction, needs_agreement in HYPOTHESES:
        differences = np.array([rho[s][left] - rho[s][right] for s in subjects])
        stats = _bootstrap(differences)
        stats.update(
            {
                "contrast": f"rho_{left} - rho_{right}",
                "predicted_direction": direction,
                "requires_direction_agreement": needs_agreement,
                "per_subject": {s: float(d) for s, d in zip(subjects, differences)},
            }
        )
        hypotheses[name] = stats
        raw_p[name] = stats["p_two_sided"]
    holm = _holm(raw_p, FAMILY_ALPHA)
    for name, _, _, direction, needs_agreement in HYPOTHESES:
        hypotheses[name]["holm"] = holm[name]
        hypotheses[name]["verdict"] = _verdict(
            hypotheses[name], direction, needs_agreement, holm[name]["rejected"]
        )

    triggered = hypotheses["H1"]["verdict"] == "支持" or hypotheses["H3"]["verdict"] == "支持"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "EXPLORATORY_POSTHOC_REGISTERED_ALL_EYEBCI_DATA_PREVIOUSLY_SEEN",
        "plan_hash": R0011.PLAN_HASH,
        "plan_amend_sha256": PLAN_AMEND_SHA256,
        "design": {
            "arms": list(R0011.EVALUATION_ARMS),
            "audit_subjects": subjects,
            "development_subjects": list(R0011.DEVELOPMENT_SUBJECTS),
            "event_seeds": list(R0011.EVENT_SEEDS),
            "common_channels": names,
            "frontopolar_channels": list(FRONTOPOLAR),
            "half_window_s": HALF_WINDOW_S,
            "selected_k": R0011.SELECTED_K,
            "bootstrap_seed": R0011.BOOTSTRAP_SEED,
            "bootstrap_resamples": R0011.BOOTSTRAP_RESAMPLES,
            "family_alpha": FAMILY_ALPHA,
            "n_comparisons": len(HYPOTHESES),
            "direction_agreement_min": DIRECTION_AGREEMENT_MIN,
            "pinned_input_files": 55,
            "workers": workers,
            "primary_estimand": "mean_subject(rho_uniform - rho_guarded), subject is n",
        },
        "per_subject": [
            {
                "subject": subject,
                "included_sessions": list(included[subject]),
                "n_true_ocular_segments": segments[subject],
                "segments_by_session": session_counts[subject],
                "rho_by_arm": rho[subject],
                "rho_seed_range_by_arm": {
                    arm: [
                        float(min(per_seed[seed][subject][arm] for seed in R0011.EVENT_SEEDS)),
                        float(max(per_seed[seed][subject][arm] for seed in R0011.EVENT_SEEDS)),
                    ]
                    for arm in R0011.EVALUATION_ARMS
                },
                "rho_by_seed": {
                    arm: [float(per_seed[seed][subject][arm]) for seed in R0011.EVENT_SEEDS]
                    for arm in R0011.EVALUATION_ARMS
                },
            }
            for subject in subjects
        ],
        "grand_mean_rho_by_arm": {
            arm: float(np.mean([rho[s][arm] for s in subjects]))
            for arm in R0011.EVALUATION_ARMS
        },
        "hypotheses": hypotheses,
        "erp_core_trigger": {
            "rule": "Either H1 or H3 meets the prespecified criterion",
            "h1_verdict": hypotheses["H1"]["verdict"],
            "h3_verdict": hypotheses["H3"]["verdict"],
            "triggered": bool(triggered),
        },
        "gates": {
            "all_11_fixed_subjects_present": len(subjects) == 11,
            "all_20_preregistered_seeds_present": len(per_seed) == 20,
            "raw_identity_sentinel_passed": True,
            "session_sets_match_r0011": True,
        },
        "development_filter_sha256": filter_hashes,
        "provenance": {
            "code_sha256": {
                name: R0011._sha256(Path(name)) for name in sorted(CODE_DEPENDENCIES)
            },
            "data_sha256": R0011._data_hashes(development_paths + audit_paths, data_root),
        },
        "wall_clock_s": round(time.time() - started, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    for handle in pinned:
        handle.close()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    payload = run(Path(args.out), args.workers)
    for name in ("H1", "H2", "H3"):
        entry = payload["hypotheses"][name]
        print(
            f"{name} {entry['contrast']}: mean {entry['mean']:+.6f} "
            f"CI {entry['ci95'][0]:+.6f},{entry['ci95'][1]:+.6f} "
            f"p_raw {entry['holm']['p_raw']:.5f} "
            f"p_holm {entry['holm']['p_holm']:.5f} "
            f"neg/pos {entry['n_negative']}/{entry['n_positive']} => {entry['verdict']}"
        )
    print(f"ERP CORE 触发：{payload['erp_core_trigger']['triggered']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
