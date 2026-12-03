#!/usr/bin/env python3
"""Measure ERP CORE P3 retention in eye-free and eye-event strata.

Strata use events from the original bipolar EOG. The all-trial measurements
are compared with the archived ERP amplitudes before reporting the strata."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE = REPO
ENGINE_PATH = BASE / "scripts/run_erpcore_confirm.py"
ENGINE_SHA256 = "e9b8f3332ca526b8f33a4157d7d72afdc69bfa26651dd87dad28ed798e72207c"
ORACLE_PATH = REPO / "figure_data/erp.json"
EXCLUSIONS_PATH = REPO / "experiments/EXP006-erpcore-confirm/official_exclusions.json"
MANIFEST_PATH = REPO / "experiments/EXP006-erpcore-confirm/data_manifest.json"
DATA_ROOT = Path(os.environ.get("ERP_DATA_ROOT", "data/erpcore_p3"))

STRATA = ("eye_free", "eye_event")
PRIMARY_ARM = "independent_eog"  # PLAN §1.5, fixed before results
ORACLE_TOLERANCE = 1e-9

sys.path.insert(0, str(BASE))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_engine():
    """Import the frozen engine by path after verifying its hash."""
    actual = _sha256(ENGINE_PATH)
    if actual != ENGINE_SHA256:
        raise RuntimeError(
            f"frozen engine drifted: {actual} != {ENGINE_SHA256}; stop and re-freeze"
        )
    spec = importlib.util.spec_from_file_location("erpcore_engine", ENGINE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["erpcore_engine"] = module
    spec.loader.exec_module(module)
    return module


E = load_engine()


# ---------------------------------------------------------------------------
# stratification (the only new decision; frozen in PLAN §1.3/§1.4)
# ---------------------------------------------------------------------------
def stratum_mask(prepared: dict) -> np.ndarray:
    """True where the trial's epoch window contains at least one detected ocular event.

    Uses the frozen `blink_labels` occupancy rule with the *full* pre-cleaning EOG event
    set, so the label does not depend on the event seed or on any cleaning arm.
    """
    window_s = E.EPOCH_TMAX_S - E.EPOCH_TMIN_S
    occupancy = E.blink_labels(prepared["start_times"], window_s, prepared["eog_times"])
    return occupancy.astype(bool)


def stratum_counts(y_task: np.ndarray, mask: np.ndarray) -> dict:
    """Target / standard counts inside each stratum, plus estimability."""
    out = {}
    for name, select in (("eye_free", ~mask), ("eye_event", mask)):
        n_target = int(np.sum(select & (y_task == 1)))
        n_standard = int(np.sum(select & (y_task == 0)))
        out[name] = {
            "n_trials": int(np.sum(select)),
            "n_target": n_target,
            "n_standard": n_standard,
            "estimable": bool(
                n_target >= E.MIN_BLINK_SEG and n_standard >= E.MIN_BLINK_SEG
            ),
        }
    return out


def evaluate_subject_strata(task: dict) -> dict:
    """One subject x all seeds x all arms: Pz amplitude on all trials and per stratum."""
    epochs = task["epochs"]
    eog_epochs = task["eog_epochs"]
    fs = task["fs"]
    y_task = task["y_task"]
    mask = task["eye_mask"]
    counts = task["counts"]
    records = {}
    for event_seed in task["event_seeds"]:
        payload = task["per_seed"][event_seed]
        models = payload["models"]
        regression = payload["regression"]
        random_matrix = E.fixed_rank_random_projection(
            epochs.shape[1],
            task["k"],
            seed=E.derive_session_seed(event_seed, f"random_rank{task['k']}"),
        )
        transformed = {
            "raw": epochs,
            "eog_regression": epochs - np.einsum("kc,nkt->nct", regression, eog_epochs),
            **{arm: models[arm].transform(epochs) for arm in E.EVENT_ARMS},
            "random_rank": E.R0011._apply_matrix(random_matrix, epochs),
        }
        all_trials, by_stratum = {}, {name: {} for name in STRATA}
        for arm in task["arms"]:
            data = transformed[arm]
            all_trials[arm] = E.p3_mean_amplitude(data, y_task, fs)
            for name, select in (("eye_free", ~mask), ("eye_event", mask)):
                if not counts[name]["estimable"]:
                    by_stratum[name][arm] = None
                    continue
                by_stratum[name][arm] = E.p3_mean_amplitude(
                    data[select], y_task[select], fs
                )
        records[event_seed] = {
            "p3_all_trials_uv": all_trials,
            "p3_by_stratum_uv": by_stratum,
            "random_projection_sha256": E.R0011._array_sha256(random_matrix),
            "filter_sha256": payload["filter_sha256"],
        }
    return {"subject": task["subject"], "seeds": records}


# ---------------------------------------------------------------------------
# statistics (all imported / frozen)
# ---------------------------------------------------------------------------
def contrast(values: np.ndarray, subjects: list[str]) -> dict:
    inference = E.subject_cluster_inference(
        values, seed=E.BOOTSTRAP_SEED, n_resamples=E.BOOTSTRAP_RESAMPLES
    )
    return {
        **inference,
        "n_negative": int(np.sum(values < 0.0)),
        "n_positive": int(np.sum(values > 0.0)),
        "per_subject": {s: float(v) for s, v in zip(subjects, values, strict=True)},
    }


def retention(values: np.ndarray, subjects: list[str]) -> dict:
    result = E.task_noninferiority(
        values,
        margin=E.RETENTION_MARGIN_UV,
        seed=E.BOOTSTRAP_SEED,
        n_resamples=E.BOOTSTRAP_RESAMPLES,
    )
    return {
        **result,
        "n_negative": int(np.sum(values < 0.0)),
        "n_positive": int(np.sum(values > 0.0)),
        "per_subject": {s: float(v) for s, v in zip(subjects, values, strict=True)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log_path = out_dir / "log.txt"
    log_handle = log_path.open("w", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    say(f"frozen engine verified: {ENGINE_SHA256}")
    exclusions = E.load_official_exclusions(EXCLUSIONS_PATH)
    candidates = [
        s for s in E.CONFIRM_SUBJECTS if s not in set(exclusions["excluded_subjects"])
    ]
    say(f"candidates after official exclusions: {len(candidates)}")

    prepared, pieces, seed_arms, subject_log, read_files = {}, {}, {}, {}, []
    event_seeds = E.EVENT_SEEDS
    for subject in candidates:
        try:
            record = E.load_erpcore_p3_subject(DATA_ROOT, subject)
            read_files.extend(record.files)
            data = E.prepare_subject(record)
            arms_by_seed = {s: E.seed_event_arms(data, s) for s in event_seeds}
        except (ValueError, FileNotFoundError) as exc:
            subject_log[subject] = {
                "included": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
            say(f"sub-{subject:03d} excluded mechanically: {exc}")
            continue
        prepared[subject] = data
        pieces[subject] = E.seed_independent_pieces(data)
        seed_arms[subject] = arms_by_seed
        mask = stratum_mask(data)
        counts = stratum_counts(data["y_task"], mask)
        data["eye_mask"] = mask
        data["counts"] = counts
        subject_log[subject] = {
            "included": True,
            "n_stimuli": data["n_stimuli"],
            "n_correct": data["n_correct"],
            "n_epochs": data["n_epochs"],
            "n_target_epochs": data["n_target_epochs"],
            "n_eog_events_detected": int(len(data["eog_times"])),
            "ocular_event_trial_rate": float(np.mean(mask)),
            "strata": counts,
            "event_source": record.event_source,
            "files": list(record.files),
        }
        say(
            f"sub-{subject:03d} prepared: {data['n_epochs']} epochs, "
            f"ocular-event trials {int(mask.sum())}/{len(mask)} "
            f"(free T/S {counts['eye_free']['n_target']}/{counts['eye_free']['n_standard']}, "
            f"event T/S {counts['eye_event']['n_target']}/{counts['eye_event']['n_standard']}, "
            f"estimable free={counts['eye_free']['estimable']} event={counts['eye_event']['estimable']})"
        )
    subjects = sorted(prepared)
    say(f"retained subjects: {len(subjects)}")
    manifest = E.verify_manifest(MANIFEST_PATH, DATA_ROOT, read_files)
    say(f"data manifest verified: {manifest.get('verified', manifest)}")

    n_channels = prepared[subjects[0]]["epochs"].shape[1]
    if n_channels != len(E.SCALP_30):
        raise RuntimeError("channel count drifted from the frozen 30-channel montage")
    k = E.k_from_channel_count(n_channels)
    arms = ("raw", "eog_regression", *E.EVENT_ARMS, "random_rank")
    say(f"C={n_channels} k={k} arms={arms}")

    tasks = []
    for subject_index, subject in enumerate(subjects):
        per_seed = {}
        for seed in event_seeds:
            models, regression, hashes = E.fit_loso_models(
                seed, subject, subjects, pieces, seed_arms, k
            )
            per_seed[seed] = {
                "models": models,
                "regression": regression,
                "filter_sha256": hashes,
            }
        tasks.append(
            {
                "subject": subject,
                "subject_index": subject_index,
                "epochs": prepared[subject]["epochs"],
                "eog_epochs": prepared[subject]["eog_epochs"],
                "fs": prepared[subject]["fs"],
                "y_task": prepared[subject]["y_task"],
                "eye_mask": prepared[subject]["eye_mask"],
                "counts": prepared[subject]["counts"],
                "arms": arms,
                "k": k,
                "event_seeds": tuple(event_seeds),
                "per_seed": per_seed,
            }
        )
    for subject in subjects:
        prepared[subject].pop("scalp_continuous", None)
        prepared[subject].pop("eog_continuous", None)
    say(f"LOSO operators fitted for {len(tasks)} subjects x {len(event_seeds)} seeds")

    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for done, result in enumerate(executor.map(evaluate_subject_strata, tasks), 1):
            results[result["subject"]] = result["seeds"]
            say(
                f"subject {done:02d}/{len(subjects)} sub-{result['subject']:03d} complete"
            )

    # ---- per-subject seed means -------------------------------------------------
    per_subject = {}
    for subject in subjects:
        seeds = results[subject]
        tag = f"sub-{subject:03d}"
        entry = {
            "all_trials": {
                arm: float(
                    np.mean([seeds[s]["p3_all_trials_uv"][arm] for s in event_seeds])
                )
                for arm in arms
            },
            "by_stratum": {},
        }
        for name in STRATA:
            if not prepared[subject]["counts"][name]["estimable"]:
                entry["by_stratum"][name] = None
                continue
            entry["by_stratum"][name] = {
                arm: float(
                    np.mean(
                        [seeds[s]["p3_by_stratum_uv"][name][arm] for s in event_seeds]
                    )
                )
                for arm in arms
            }
        per_subject[tag] = entry

    # ---- reproduction sentinel --------------------------------------------------
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    oracle_by_subject = {
        row["subject"]: row["mean_seed_p3_mean_amplitude_uv_by_arm"]
        for row in oracle["per_subject"]
    }
    sentinel = {"tolerance": ORACLE_TOLERANCE, "checked": 0, "max_abs_diff": 0.0}
    missing = sorted(set(oracle_by_subject) ^ {f"sub-{s:03d}" for s in subjects})
    if missing:
        sentinel["cohort_mismatch"] = missing
    for tag, values in per_subject.items():
        if tag not in oracle_by_subject:
            continue
        for arm, value in values["all_trials"].items():
            reference = oracle_by_subject[tag][arm]
            delta = abs(value - reference)
            sentinel["max_abs_diff"] = max(sentinel["max_abs_diff"], delta)
            sentinel["checked"] += 1
    sentinel["passed"] = not missing and sentinel["max_abs_diff"] <= ORACLE_TOLERANCE
    say(
        f"reproduction sentinel: checked {sentinel['checked']} subject-arm means, "
        f"max |diff| = {sentinel['max_abs_diff']:.3e}, passed = {sentinel['passed']}"
    )
    if not sentinel["passed"]:
        payload = {
            "status": "SENTINEL_FAILED_NO_STRATIFIED_RESULT_READ",
            "sentinel": sentinel,
            "subject_log": {f"sub-{s:03d}": e for s, e in subject_log.items()},
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        say("STOP: sentinel failed; stratified endpoints were not summarised")
        log_handle.close()
        return 2

    # ---- stratified endpoints ----------------------------------------------------
    cleaning_arms = [a for a in arms if a != "raw"]
    estimable = {
        name: [
            f"sub-{s:03d}" for s in subjects if prepared[s]["counts"][name]["estimable"]
        ]
        for name in STRATA
    }
    both = [tag for tag in estimable["eye_free"] if tag in estimable["eye_event"]]
    say(
        "estimable subjects: "
        f"eye_free {len(estimable['eye_free'])}, eye_event {len(estimable['eye_event'])}, "
        f"both {len(both)}"
    )

    output = {
        "status": "EXPLORATORY_STRATIFIED_RETENTION_ERP_CORE_P3",
        "primary_arm": PRIMARY_ARM,
        "primary_endpoint": "Pz 300-600 ms target-minus-standard, cleaned minus raw, per stratum",
        "retention_margin_uv": E.RETENTION_MARGIN_UV,
        "strata_definition": {
            "source": "pre-cleaning bipolar EOG only (HEOG_left-HEOG_right; FP2-VEOG_lower)",
            "detector": "frozen detect_eog_event_times: 1-10 Hz, robust z>6.0, min separation 0.3 s",
            "polarities": ["VEOG_blink+", "HEOG+", "-HEOG+"],
            "rule": "eye_event iff >=1 detected event time inside [onset-0.2 s, onset+0.8 s)",
            "estimability_floor": {
                "n_target_min": E.MIN_BLINK_SEG,
                "n_standard_min": E.MIN_BLINK_SEG,
            },
            "seed_independent": True,
            "identical_across_arms": True,
        },
        "design": {
            "n_retained": len(subjects),
            "subjects": [f"sub-{s:03d}" for s in subjects],
            "arms": list(arms),
            "k": k,
            "n_channels": n_channels,
            "event_seeds": list(event_seeds),
            "bootstrap_seed": E.BOOTSTRAP_SEED,
            "bootstrap_resamples": E.BOOTSTRAP_RESAMPLES,
            "official_exclusions": exclusions["excluded_subjects"],
            "evidence_level": "exploratory",
        },
        "sentinel_r0015_reproduction": sentinel,
        "estimable_subjects": {k2: v for k2, v in estimable.items()},
        "estimable_both_strata": both,
        "non_estimable_cells": {
            f"sub-{s:03d}": [
                name for name in STRATA if not prepared[s]["counts"][name]["estimable"]
            ]
            for s in subjects
            if any(not prepared[s]["counts"][name]["estimable"] for name in STRATA)
        },
        "ocular_event_trial_rate": {
            f"sub-{s:03d}": subject_log[s]["ocular_event_trial_rate"] for s in subjects
        },
        "raw_amplitude": {},
        "within_stratum_cleaned_minus_raw": {},
        "between_stratum_paired": {},
        "all_trials_cleaned_minus_raw": {},
        "per_subject": per_subject,
        "subject_log": {f"sub-{s:03d}": e for s, e in subject_log.items()},
        "provenance": {
            "engine": str(ENGINE_PATH),
            "engine_sha256": ENGINE_SHA256,
            "oracle": str(ORACLE_PATH),
            "oracle_sha256": _sha256(ORACLE_PATH),
            "plan": "Stratified ERP CORE P3 retention plan (2026-09-17)",
            "data_root": str(DATA_ROOT),
            "interpreter": sys.executable,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }

    # all-trial retention (reproduces the manuscript's existing arm verdicts)
    tags_all = [f"sub-{s:03d}" for s in subjects]
    for arm in cleaning_arms:
        values = np.array(
            [
                per_subject[t]["all_trials"][arm] - per_subject[t]["all_trials"]["raw"]
                for t in tags_all
            ]
        )
        output["all_trials_cleaned_minus_raw"][arm] = retention(values, tags_all)

    for name in STRATA:
        tags = estimable[name]
        output["raw_amplitude"][name] = {
            "n": len(tags),
            "per_subject": {t: per_subject[t]["by_stratum"][name]["raw"] for t in tags},
            "mean": float(
                np.mean([per_subject[t]["by_stratum"][name]["raw"] for t in tags])
            ),
        }
        output["within_stratum_cleaned_minus_raw"][name] = {}
        for arm in cleaning_arms:
            values = np.array(
                [
                    per_subject[t]["by_stratum"][name][arm]
                    - per_subject[t]["by_stratum"][name]["raw"]
                    for t in tags
                ]
            )
            output["within_stratum_cleaned_minus_raw"][name][arm] = retention(
                values, tags
            )

    for arm in cleaning_arms:
        values = np.array(
            [
                (
                    per_subject[t]["by_stratum"]["eye_free"][arm]
                    - per_subject[t]["by_stratum"]["eye_free"]["raw"]
                )
                - (
                    per_subject[t]["by_stratum"]["eye_event"][arm]
                    - per_subject[t]["by_stratum"]["eye_event"]["raw"]
                )
                for t in both
            ]
        )
        output["between_stratum_paired"][arm] = {
            "definition": "(cleaned-raw)_eye_free minus (cleaned-raw)_eye_event, paired within subject",
            "n_both_strata": len(both),
            **contrast(values, both),
        }

    output["wall_clock_s"] = time.time() - started
    (out_dir / "metrics.json").write_text(
        json.dumps(output, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    primary = output["within_stratum_cleaned_minus_raw"]
    for name in STRATA:
        row = primary[name][PRIMARY_ARM]
        say(
            f"{PRIMARY_ARM} {name}: mean {row['mean']:+.4f} uV "
            f"CI [{row['mean_ci95'][0]:+.4f},{row['mean_ci95'][1]:+.4f}] "
            f"NI_p {row['noninferiority_p']:.4g} pass={row['noninferiority_pass']} n={row['n']}"
        )
    row = output["between_stratum_paired"][PRIMARY_ARM]
    say(
        f"{PRIMARY_ARM} eye_free minus eye_event: mean {row['mean']:+.4f} uV "
        f"CI [{row['mean_ci95'][0]:+.4f},{row['mean_ci95'][1]:+.4f}] n={row['n_both_strata']}"
    )
    say(f"wall clock {output['wall_clock_s']:.1f} s")
    log_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
