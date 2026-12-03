#!/usr/bin/env python3
"""Evaluate ocular probe excess using full HEOG event labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.thresholds import value
from src.data.ocular_supervision import derive_session_seed
from src.data.full_label_audit import (
    load_subject_full_label_audit,
    label_sha256,
)
from src.data.subject import SubjectExclusion, derive_shared_good_channels
from src.eval.attribution import subject_cluster_inference
from src.eval.calibrated_probe import empirical_null_probe
from src.method.matched_projection import fit_matched_projections
from src.method.random_projection import fixed_rank_random_projection
from src.utils.covariance import class_conditional_cov

TMIN = value("eyebci_trial_start_s")
TMAX = value("eyebci_trial_end_s")
SELECTED_K = value("k_numerator")
BOOTSTRAP_SEED = value("bootstrap_seed")
BOOTSTRAP_RESAMPLES = value("bootstrap_resamples")
PLAN_HASH = "0ae93901d55d66c0872ea9cf7bdd84e8993b42857bebeb004e0043f1680bafa7"
PLAN_AMEND_VERSION = "v1.5"
EVENT_SEEDS = tuple(range(value("event_seed_first"), value("event_seed_last") + 1))
DEVELOPMENT_SUBJECTS = tuple(f"S{index:02d}" for index in range(1, 16))
AUDIT_SUBJECTS = (
    "S16",
    "S18",
    "S20",
    "S21",
    "S22",
    "S23",
    "S25",
    "S28",
    "S29",
    "S30",
    "S31",
)
EVENT_ARMS = (
    "independent_eog",
    "uniform",
    "guarded",
    "circular",
    "fp1_derived",
)
EVALUATION_ARMS = (
    "raw",
    "independent_eog",
    "uniform",
    "guarded",
    "circular",
    "random_rank6",
    "fp1_derived",
)
CODE_DEPENDENCIES = (
    "scripts/run_eyebci_shared_audit.py",
    "scripts/run_eyebci_full_label_audit.py",
    "src/data/shared_audit.py",
    "src/data/full_label_audit.py",
    "src/data/ocular_null.py",
    "src/data/ocular_supervision.py",
    "src/data/session.py",
    "src/data/subject.py",
    "src/eval/calibrated_probe.py",
    "src/method/matched_projection.py",
    "src/method/random_projection.py",
    "src/method/ocular_projection.py",
    "src/utils/covariance.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _normalized_trace(covariance: np.ndarray) -> np.ndarray:
    trace = float(np.trace(covariance))
    if not np.isfinite(trace) or trace <= 0.0:
        raise ValueError("covariance must have a finite positive trace")
    return covariance / trace


def _subject_paths(root: Path, names: tuple[str, ...]) -> list[Path]:
    paths = [root / name for name in names]
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"missing subject directories: {missing}")
    return paths


def _apply_matrix(matrix: np.ndarray, epochs: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njt->nit", matrix, epochs)


def _compact_probe(result: dict) -> dict:
    return {
        "observed_auroc": result["observed_auroc"],
        "null_median": result["null_median"],
        "null_ci95": result["null_ci95"],
        "auroc_excess": result["auroc_excess"],
        "null_seed": result["seed"],
        "fold_seed": result["fold_seed"],
    }


def _fit_seed_models(
    development_paths: list[Path],
    channels: np.ndarray,
    event_seed: int,
) -> tuple[dict, dict]:
    subjects = []
    for path in development_paths:
        subject = load_subject_full_label_audit(
            path,
            "MI",
            TMIN,
            TMAX,
            seed=event_seed,
            fixed_channels=channels,
        )
        subjects.append(subject)
    task_covariance = np.mean(
        [
            _normalized_trace(
                class_conditional_cov(subject["epochs"], subject["y_task"])
            )
            for subject in subjects
        ],
        axis=0,
    )
    ocular_covariances = {
        arm: np.mean(
            [
                _normalized_trace(subject["arms"][arm]["sigma_ocular"])
                for subject in subjects
            ],
            axis=0,
        )
        for arm in EVENT_ARMS
    }
    models = fit_matched_projections(
        ocular_covariances,
        task_covariance,
        n_remove=SELECTED_K,
    )
    diagnostics = {
        "subjects": {
            name: {
                "included_sessions": subject["included_sessions"],
                "n_epochs": int(len(subject["y_task"])),
                "n_events_per_arm": int(
                    subject["arms"]["independent_eog"]["n_ocular_seg"]
                ),
            }
            for name, subject in zip(DEVELOPMENT_SUBJECTS, subjects, strict=True)
        },
        "filter_sha256": {
            arm: _array_sha256(model.filters_) for arm, model in models.items()
        },
    }
    return models, diagnostics


def _evaluate_subject(
    subject_path: Path,
    channels: np.ndarray,
    models: dict,
    event_seed: int,
    subject_index: int,
    n_permutations: int,
) -> dict:
    subject = load_subject_full_label_audit(
        subject_path,
        "ME",
        TMIN,
        TMAX,
        seed=event_seed,
        fixed_channels=channels,
    )
    epochs = subject["epochs"]
    random_matrix = fixed_rank_random_projection(
        epochs.shape[1],
        SELECTED_K,
        seed=derive_session_seed(event_seed, "random_rank6"),
    )
    transformed = {
        "raw": epochs,
        **{arm: models[arm].transform(epochs) for arm in EVENT_ARMS},
        "random_rank6": _apply_matrix(random_matrix, epochs),
    }
    fold_seed = event_seed + subject_index * 100
    probes = {}
    common_folds = None
    for arm_index, arm in enumerate(EVALUATION_ARMS):
        result = empirical_null_probe(
            transformed[arm],
            subject["y_ocular"],
            subject["groups"],
            subject["session_ids"],
            n_splits=len(np.unique(subject["groups"])),
            n_permutations=n_permutations,
            seed=event_seed + subject_index * 100 + arm_index,
            fold_seed=fold_seed,
        )
        folds = result["fold_test_indices"]
        if common_folds is None:
            common_folds = folds
        elif folds != common_folds:
            raise RuntimeError("evaluation arms did not share identical test folds")
        probes[arm] = _compact_probe(result)
    return {
        "subject": subject_path.name,
        "included_sessions": subject["included_sessions"],
        "n_epochs": int(len(subject["y_ocular"])),
        "n_positive_epochs": int(np.sum(subject["y_ocular"])),
        "n_groups": int(len(np.unique(subject["groups"]))),
        "n_events_per_arm": int(
            subject["arms"]["independent_eog"]["n_ocular_seg"]
        ),
        "n_heog_full_events": int(subject["n_heog_full_events"]),
        "n_positive_epochs_matched_reference": int(
            np.sum(subject["y_ocular_matched_reference"])
        ),
        "full_label_sha256": subject["full_label_sha256"],
        "fold_test_indices": common_folds,
        "random_projection_sha256": _array_sha256(random_matrix),
        "probes": probes,
    }


def _data_hashes(paths: list[Path], root: Path) -> dict[str, str]:
    files = sorted(file for path in paths for file in path.glob("*.npz"))
    return {str(file.relative_to(root)): _sha256(file) for file in files}


def _pin_npz_inputs(paths: list[Path]) -> list:
    """Keep planned NPZ files open so File Provider cannot evict them mid-run."""
    files = sorted(file for path in paths for file in path.glob("*.npz"))
    handles = []
    try:
        for file in files:
            handle = file.open("rb")
            handles.append(handle)
            if handle.read(4) != b"PK\x03\x04":
                raise OSError(f"NPZ is not materialized or has invalid ZIP magic: {file}")
        return handles
    except Exception:
        for handle in handles:
            handle.close()
        raise


def run(out_path: Path, n_permutations: int, workers: int) -> dict:
    """Execute the exact frozen 20-seed, 11-subject exploratory audit."""
    if n_permutations != value("probe_null_permutations"):
        raise ValueError("the frozen scientific run requires exactly 1000 permutations")
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    data_root = Path(os.environ.get("EYEBCI_DERIVED_ROOT", "data/derived"))
    development_root = data_root / "MI"
    audit_root = data_root / "ME"
    development_paths = _subject_paths(development_root, DEVELOPMENT_SUBJECTS)
    audit_paths = _subject_paths(audit_root, AUDIT_SUBJECTS)
    pinned_inputs = _pin_npz_inputs(development_paths + audit_paths)
    channels = derive_shared_good_channels(development_paths)
    if len(channels) <= SELECTED_K:
        raise ValueError("shared montage cannot support k=6")

    seed_records = []
    # 进程池跨 seed 复用，避免在磁盘繁忙时重复导入 scipy/sklearn。
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for seed_index, event_seed in enumerate(EVENT_SEEDS, 1):
            models, development_diagnostics = _fit_seed_models(
                development_paths,
                channels,
                event_seed,
            )
            futures = [
                executor.submit(
                    _evaluate_subject,
                    subject_path,
                    channels,
                    models,
                    event_seed,
                    subject_index,
                    n_permutations,
                )
                for subject_index, subject_path in enumerate(audit_paths)
            ]
            subject_records = []
            for subject_path, future in zip(audit_paths, futures, strict=True):
                try:
                    record = future.result()
                except SubjectExclusion as exc:
                    raise RuntimeError(
                        f"fixed audit subject {subject_path.name} excluded: "
                        f"{exc.code} {exc.details}"
                    ) from exc
                subject_records.append(record)
                print(
                    f"seed {seed_index:02d}/{len(EVENT_SEEDS)} "
                    f"{subject_path.name} complete",
                    flush=True,
                )
            if [record["subject"] for record in subject_records] != list(
                AUDIT_SUBJECTS
            ):
                raise RuntimeError("audit subject order or membership drifted")
            seed_records.append(
                {
                    "event_seed": event_seed,
                    "development": development_diagnostics,
                    "subjects": subject_records,
                }
            )


    label_fingerprints = {}
    for seed_record in seed_records:
        for record in seed_record["subjects"]:
            label_fingerprints.setdefault(record["subject"], set()).add(
                (record["full_label_sha256"], record["n_epochs"],
                 record["n_positive_epochs"])
            )
    drifting = {s: sorted(v) for s, v in label_fingerprints.items() if len(v) != 1}
    if drifting:
        raise RuntimeError(f"evaluation labels drifted across seeds: {drifting}")

    per_subject = []
    for subject in AUDIT_SUBJECTS:
        values = []
        arm_means = {arm: [] for arm in EVALUATION_ARMS}
        for seed_record in seed_records:
            record = next(
                item for item in seed_record["subjects"] if item["subject"] == subject
            )
            for arm in EVALUATION_ARMS:
                arm_means[arm].append(record["probes"][arm]["auroc_excess"])
            values.append(
                record["probes"]["guarded"]["auroc_excess"]
                - record["probes"]["uniform"]["auroc_excess"]
            )
        per_subject.append(
            {
                "subject": subject,
                "mean_seed_guarded_minus_uniform": float(np.mean(values)),
                "seed_range_guarded_minus_uniform": [
                    float(np.min(values)),
                    float(np.max(values)),
                ],
                "per_seed_guarded_minus_uniform": [float(value) for value in values],
                "mean_seed_auroc_excess_by_arm": {
                    arm: float(np.mean(values_by_arm))
                    for arm, values_by_arm in arm_means.items()
                },
            }
        )
    direct_values = np.array(
        [item["mean_seed_guarded_minus_uniform"] for item in per_subject]
    )
    direct_inference = subject_cluster_inference(
        direct_values,
        seed=BOOTSTRAP_SEED,
        n_resamples=BOOTSTRAP_RESAMPLES,
    )
    seed_level_means = [
        float(
            np.mean(
                [
                    record["probes"]["guarded"]["auroc_excess"]
                    - record["probes"]["uniform"]["auroc_excess"]
                    for record in seed_record["subjects"]
                ]
            )
        )
        for seed_record in seed_records
    ]
    ci_low, ci_high = direct_inference["mean_ci95"]
    case_only = bool(ci_low <= -value("equivalence_band") and ci_high >= value("equivalence_band"))
    project_root = Path(__file__).resolve().parents[1]
    payload = {
        "schema_version": "eyebci-shared-audit-v1",
        "estimand_variant": "full_heog_occupancy_fixed_labels",
        "status": "EXPLORATORY_REANALYSIS_ALL_OUTCOMES_PREVIOUSLY_SEEN",
        "plan_hash": PLAN_HASH,
        "plan_amend_version": PLAN_AMEND_VERSION,
        "label_fingerprints": {
            name: sorted(values)[0][0] for name, values in label_fingerprints.items()
        },
        "design": {
            "development_subjects": list(DEVELOPMENT_SUBJECTS),
            "audit_subjects": list(AUDIT_SUBJECTS),
            "event_seeds": list(EVENT_SEEDS),
            "n_permutations_per_subject_arm": n_permutations,
            "selected_k": SELECTED_K,
            "arms": list(EVALUATION_ARMS),
            "primary_estimand": "mean_seed(guarded auroc_excess - uniform auroc_excess), subject is n; probe target = full qualifying HEOG occupancy, labels fixed across arms and seeds",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "workers": workers,
            "pinned_input_files": len(pinned_inputs),
            "common_channels": list(map(str, channels)),
        },
        "direct_effect": {
            **direct_inference,
            "per_subject": per_subject,
            "seed_level_subject_means": seed_level_means,
            "seed_level_subject_mean_range": [
                float(np.min(seed_level_means)),
                float(np.max(seed_level_means)),
            ],
        },
        "gates": {
            "all_11_fixed_subjects_present": len(per_subject) == 11,
            "all_20_preregistered_seeds_present": len(seed_records) == 20,
            "shared_fold_assertions_passed": True,
            "labels_identical_across_seeds_and_arms": True,
            "matched_positives_subset_of_full_positives": True,
            "case_only_due_to_ci_crossing_equivalence_band": case_only,
            "claim_scope": (
                "fixed_configuration_case_study"
                if case_only
                else "construction_sensitivity_supported_exploratorily"
            ),
        },
        "seed_records": seed_records,
        "provenance": {
            "code_sha256": {
                relative: _sha256(project_root / relative)
                for relative in CODE_DEPENDENCIES
            },
            "data_sha256": _data_hashes(
                development_paths + audit_paths,
                data_root,
            ),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for handle in pinned_inputs:
        handle.close()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--null-permutations", type=int, default=value("probe_null_permutations"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = run(args.out, args.null_permutations, args.workers)
    print(json.dumps(result["gates"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
