#!/usr/bin/env python3
"""Evaluate extended-infomax ICA with ICLabel on ERP CORE P3.

ICA is fitted and applied in the common-average reference. Cleaned data
are returned to the P9/P10 reference for Pz evaluation."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "expa01", HERE / "run_strata.py"
)
A = importlib.util.module_from_spec(_spec)
sys.modules["expa01"] = A
_spec.loader.exec_module(A)
E = A.E
from src.thresholds import value

import mne
import mne_icalabel

# ---- ICLabel conditions (PLAN §1.2) ---------------------------------------
ICLABEL_BAND_HZ = tuple(value("ica_fit_band_hz"))
ICA_METHOD = "infomax"
ICA_FIT_PARAMS = dict(extended=True)
ICA_RANDOM_STATE = value("bootstrap_seed")
MONTAGE = (
    "standard_1005"  # ICLabel needs electrode positions for its topographic feature
)
EYE_LABEL = "eye blink"
EYE_PROB_MIN = value("ica_eye_probability")
TUTORIAL_KEEP = ("brain", "other")
ARMS = ("ica_iclabel_eye", "ica_iclabel_tutorial")


def analysis_raw(record) -> "mne.io.BaseRaw":
    """The frozen analysis signal: 0.1-45 Hz, 256 Hz, P9/P10 average reference, 30 scalp."""
    raw = record.raw.copy().pick(list(E.SCALP_30))
    raw.filter(E.BANDPASS_HZ[0], E.BANDPASS_HZ[1], verbose="ERROR")
    raw.resample(E.ANALYSIS_SFREQ_HZ, verbose="ERROR")
    raw.set_eeg_reference(list(E.REFERENCE_CHANNELS), verbose="ERROR")
    return raw


def iclabel_fit_raw(record) -> "mne.io.BaseRaw":
    """The ICLabel-conforming copy: 1-100 Hz, 256 Hz, common average reference."""
    raw = record.raw.copy().pick(list(E.SCALP_30))
    raw.filter(ICLABEL_BAND_HZ[0], ICLABEL_BAND_HZ[1], verbose="ERROR")
    raw.resample(E.ANALYSIS_SFREQ_HZ, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    raw.set_montage(MONTAGE, match_case=False, verbose="ERROR")
    return raw


def epoch_like_frozen(raw, record) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen epoching: correct trials only, [-0.2, 0.8) s, µV, plus the epoch start times."""
    fs = float(raw.info["sfreq"])
    data = raw.get_data() * 1e6
    n_times = int(round((E.EPOCH_TMAX_S - E.EPOCH_TMIN_S) * fs))
    starts, labels = [], []
    for position, onset in enumerate(record.stimulus_times):
        if not record.is_correct[position]:
            continue
        first = int(round((onset + E.EPOCH_TMIN_S) * fs))
        if first < 0 or first + n_times > data.shape[1]:
            continue
        starts.append(first)
        labels.append(int(record.is_target[position]))
    first_samples = np.array(starts, dtype=int)
    epochs = np.stack([data[:, a : a + n_times] for a in first_samples])
    return epochs, np.array(labels, dtype=np.int64), first_samples / fs


def run_subject(subject: int, data_root: Path) -> dict:
    record = E.load_erpcore_p3_subject(data_root, subject)
    fit_raw = iclabel_fit_raw(record)
    n_components = len(E.SCALP_30) - 1  # rank after common average reference
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        max_iter="auto",
        method=ICA_METHOD,
        random_state=ICA_RANDOM_STATE,
        fit_params=dict(ICA_FIT_PARAMS),
    )
    ica.fit(fit_raw, verbose="ERROR")
    labelled = mne_icalabel.label_components(fit_raw, ica, method="iclabel")
    labels = list(labelled["labels"])
    probabilities = np.asarray(labelled["y_pred_proba"], dtype=float)

    exclude = {
        "ica_iclabel_eye": [
            index
            for index, label in enumerate(labels)
            if label == EYE_LABEL and probabilities[index] >= EYE_PROB_MIN
        ],
        "ica_iclabel_tutorial": [
            index for index, label in enumerate(labels) if label not in TUTORIAL_KEEP
        ],
    }

    base = analysis_raw(record)
    raw_epochs, y_task, start_times = epoch_like_frozen(base, record)
    fs = float(base.info["sfreq"])

    eog_times = (
        E.detect_eog_event_times
    )  # frozen detector, used through prepare_subject
    prepared = E.prepare_subject(record)
    mask = A.stratum_mask(prepared)
    counts = A.stratum_counts(prepared["y_task"], mask)
    if prepared["n_epochs"] != len(y_task) or not np.array_equal(
        prepared["y_task"], y_task
    ):
        raise RuntimeError("trial set drifted from the frozen pipeline")

    amplitudes = {"raw": E.p3_mean_amplitude(raw_epochs, y_task, fs)}
    stratified = {
        name: {"raw": None} if not counts[name]["estimable"] else {}
        for name in A.STRATA
    }
    for name, select in (("eye_free", ~mask), ("eye_event", mask)):
        if counts[name]["estimable"]:
            stratified[name]["raw"] = E.p3_mean_amplitude(
                raw_epochs[select], y_task[select], fs
            )
    for arm in ARMS:
        cleaned_raw_obj = base.copy()
        if exclude[arm]:
            # 解混矩阵在 common average 上拟合，
            # 就必须在 common average 上作用。先把评价信号转成 average 参考，


            # exclude 为空时本臂是 no-op，保持与 r0002 逐位一致，不做无谓回转。
            cleaned_raw_obj.set_eeg_reference("average", verbose="ERROR")
            ica.apply(cleaned_raw_obj, exclude=list(exclude[arm]), verbose="ERROR")
            cleaned_raw_obj.set_eeg_reference(
                list(E.REFERENCE_CHANNELS), verbose="ERROR"
            )
        cleaned_epochs, y_check, _ = epoch_like_frozen(cleaned_raw_obj, record)
        if not np.array_equal(y_check, y_task):
            raise RuntimeError("trial labels drifted between arms")
        amplitudes[arm] = E.p3_mean_amplitude(cleaned_epochs, y_task, fs)
        for name, select in (("eye_free", ~mask), ("eye_event", mask)):
            if counts[name]["estimable"]:
                stratified[name][arm] = E.p3_mean_amplitude(
                    cleaned_epochs[select], y_task[select], fs
                )
            else:
                stratified[name][arm] = None
    return {
        "subject": f"sub-{subject:03d}",
        "n_epochs": int(len(y_task)),
        "n_components": int(n_components),
        "labels": labels,
        "label_probabilities": [float(p) for p in probabilities],
        "excluded": {arm: [int(i) for i in exclude[arm]] for arm in ARMS},
        "n_excluded": {arm: len(exclude[arm]) for arm in ARMS},
        "p3_all_trials_uv": amplitudes,
        "p3_by_stratum_uv": stratified,
        "strata": counts,
        "ocular_event_trial_rate": float(np.mean(mask)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--subjects", type=str, default="")
    args = parser.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log_handle = (out_dir / "log.txt").open("w", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    oracle = json.loads(A.ORACLE_PATH.read_text(encoding="utf-8"))
    cohort = [row["subject"] for row in oracle["per_subject"]]
    subjects = [int(tag.split("-")[1]) for tag in cohort]
    if args.subjects:
        wanted = {int(x) for x in args.subjects.split(",")}
        subjects = [s for s in subjects if s in wanted]
    say(f"ERP archive cohort: {len(cohort)} subjects; running {len(subjects)}")
    say(
        f"mne {mne.__version__}, mne-icalabel {mne_icalabel.__version__}, "
        f"python {platform.python_version()}"
    )

    per_subject, failures = {}, {}
    for index, subject in enumerate(subjects, 1):
        try:
            result = run_subject(subject, A.DATA_ROOT)
        except Exception as exc:  # recorded, never silently skipped
            failures[f"sub-{subject:03d}"] = f"{type(exc).__name__}: {exc}"
            say(f"sub-{subject:03d} FAILED: {type(exc).__name__}: {exc}")
            continue
        per_subject[result["subject"]] = result
        say(
            f"{index:02d}/{len(subjects)} {result['subject']}: "
            f"excluded eye={result['n_excluded']['ica_iclabel_eye']} "
            f"tutorial={result['n_excluded']['ica_iclabel_tutorial']} "
            f"raw Pz {result['p3_all_trials_uv']['raw']:+.3f} "
            f"eye {result['p3_all_trials_uv']['ica_iclabel_eye']:+.3f} "
            f"tut {result['p3_all_trials_uv']['ica_iclabel_tutorial']:+.3f}"
        )

    tags = sorted(per_subject)
    output = {
        "status": "EXPLORATORY_ICA_ICLABEL_BASELINE_ERP_CORE_P3",
        "plan": "ERP CORE P3 ICA and same-reference application (2026-09-23)",
        "conditions": {
            "fit_band_hz": list(ICLABEL_BAND_HZ),
            "fit_reference": "common average",
            "montage": MONTAGE,
            "ica_method": ICA_METHOD,
            "ica_fit_params": ICA_FIT_PARAMS,
            "n_components": len(E.SCALP_30) - 1,
            "random_state": ICA_RANDOM_STATE,
            "analysis_band_hz": list(E.BANDPASS_HZ),
            "analysis_reference": list(E.REFERENCE_CHANNELS),
            "apply_reference": "common average (switched before ica.apply, converted back to P9/P10 after)",
            "reference_consistency_fix": (
                "r0003: ica.apply is performed in the same common-average reference the "
                "unmixing matrix was fitted in, then the cleaned signal is converted back "
                "to the P9/P10 analysis reference."
            ),
            "fitted_within_subject": True,
            "information_note": (
                "fitted on the evaluated subject's own recording; the projection arms are "
                "leave-one-subject-out, so this baseline is information-favoured"
            ),
            "exclusion_rules": {
                "ica_iclabel_eye": f"argmax label == '{EYE_LABEL}' and p >= {EYE_PROB_MIN}",
                "ica_iclabel_tutorial": f"argmax label not in {list(TUTORIAL_KEEP)}",
            },
        },
        "versions": {
            "mne": mne.__version__,
            "mne_icalabel": mne_icalabel.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "interpreter": sys.executable,
        },
        "design": {
            "n_retained": len(tags),
            "subjects": tags,
            "evidence_level": "exploratory",
            "retention_margin_uv": E.RETENTION_MARGIN_UV,
        },
        "failures": failures,
        "per_subject": per_subject,
        "all_trials_cleaned_minus_raw": {},
        "within_stratum_cleaned_minus_raw": {},
        "between_stratum_paired": {},
    }

    for arm in ARMS:
        values = np.array(
            [
                per_subject[t]["p3_all_trials_uv"][arm]
                - per_subject[t]["p3_all_trials_uv"]["raw"]
                for t in tags
            ]
        )
        output["all_trials_cleaned_minus_raw"][arm] = A.retention(values, tags)

    estimable = {
        name: [t for t in tags if per_subject[t]["strata"][name]["estimable"]]
        for name in A.STRATA
    }
    both = [t for t in estimable["eye_free"] if t in estimable["eye_event"]]
    output["estimable_subjects"] = estimable
    output["estimable_both_strata"] = both
    for name in A.STRATA:
        selected = estimable[name]
        output["within_stratum_cleaned_minus_raw"][name] = {}
        for arm in ARMS:
            values = np.array(
                [
                    per_subject[t]["p3_by_stratum_uv"][name][arm]
                    - per_subject[t]["p3_by_stratum_uv"][name]["raw"]
                    for t in selected
                ]
            )
            output["within_stratum_cleaned_minus_raw"][name][arm] = A.retention(
                values, selected
            )
    for arm in ARMS:
        values = np.array(
            [
                (
                    per_subject[t]["p3_by_stratum_uv"]["eye_free"][arm]
                    - per_subject[t]["p3_by_stratum_uv"]["eye_free"]["raw"]
                )
                - (
                    per_subject[t]["p3_by_stratum_uv"]["eye_event"][arm]
                    - per_subject[t]["p3_by_stratum_uv"]["eye_event"]["raw"]
                )
                for t in both
            ]
        )
        output["between_stratum_paired"][arm] = {
            "definition": "(cleaned-raw)_eye_free minus (cleaned-raw)_eye_event, paired within subject",
            "n_both_strata": len(both),
            **A.contrast(values, both),
        }

    output["wall_clock_s"] = time.time() - started
    (out_dir / "metrics.json").write_text(
        json.dumps(output, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    for arm in ARMS:
        row = output["all_trials_cleaned_minus_raw"][arm]
        say(
            f"{arm}: mean {row['mean']:+.4f} uV CI "
            f"[{row['mean_ci95'][0]:+.4f},{row['mean_ci95'][1]:+.4f}] "
            f"NI_p {row['noninferiority_p']:.4g} pass={row['noninferiority_pass']} n={row['n']}"
        )
        for name in A.STRATA:
            srow = output["within_stratum_cleaned_minus_raw"][name][arm]
            say(
                f"  {name}: {srow['mean']:+.4f} "
                f"[{srow['mean_ci95'][0]:+.4f},{srow['mean_ci95'][1]:+.4f}] "
                f"pass={srow['noninferiority_pass']} n={srow['n']}"
            )
        brow = output["between_stratum_paired"][arm]
        say(
            f"  free-minus-event: {brow['mean']:+.4f} "
            f"[{brow['mean_ci95'][0]:+.4f},{brow['mean_ci95'][1]:+.4f}] n={brow['n_both_strata']}"
        )
    say(f"wall clock {output['wall_clock_s']:.1f} s")
    log_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
