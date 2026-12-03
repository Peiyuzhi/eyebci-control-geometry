#!/usr/bin/env python3
"""Evaluate the ERP CORE P3 co-primary probe contrasts and the Pz retention endpoint."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.thresholds import value
from src.data.ocular_supervision import derive_session_seed, detect_eog_event_times
from src.data.session import blink_labels
from src.data.shared_audit import blocked_group_ids, build_shared_audit_event_arms
from src.data.subject import MIN_BLINK_SEG
from src.eval.attribution import subject_cluster_inference, task_noninferiority
from src.eval.calibrated_probe import empirical_null_probe
from src.method.matched_projection import fit_matched_projections
from src.method.ocular_cov import blink_cov
from src.method.random_projection import fixed_rank_random_projection
from src.utils.covariance import class_conditional_cov


def _load_frozen_runner():
    """Load the shared Eye-BCI analysis settings and functions."""
    path = Path(__file__).resolve().with_name("run_eyebci_shared_audit.py")
    spec = importlib.util.spec_from_file_location("eyebci_r0011_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R0011 = _load_frozen_runner()

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
SCHEMA_VERSION = "erpcore-p3-confirm-v1"
PLAN_HASH = R0011.PLAN_HASH  # PLAN.md v1.1
PLAN_AMEND_SHA256 = (
    "4e4a385e7865d26d8ca27f9a93a3e0574882d3e14f98d9039c8faf5ba0007ccf"  # v1.3a
)
FREEZE_RECORD_RELPATH = "config/erp_code.sha256"
EVENT_SEEDS = R0011.EVENT_SEEDS  # PLAN §6，20 个
BOOTSTRAP_SEED = R0011.BOOTSTRAP_SEED  # PLAN §6，2026090299
BOOTSTRAP_RESAMPLES = R0011.BOOTSTRAP_RESAMPLES  # PLAN §6，20,000
N_PERMUTATIONS = value("probe_null_permutations")
SIGNFLIP_MONTE_CARLO = value("signflip_monte_carlo")
SIGNFLIP_EXACT_MAX_N = value("signflip_exact_max_n")
SIGNFLIP_SEED = BOOTSTRAP_SEED
HALF_WINDOW_S = value("half_window_s")
FAMILY_ALPHA = value("erp_family_alpha")
EQUIVALENCE_BAND = value("equivalence_band")
RETENTION_MARGIN_UV = value("erp_retention_uv")
RETENTION_ALPHA = value("retention_alpha")
K_RULE_NUMERATOR = value("k_numerator")
K_RULE_DENOMINATOR = value("k_denominator")
IO_ONLY_SUBJECTS = tuple(range(1, 6))  # PLAN §0：001–005 只做 I/O
CONFIRM_SUBJECTS = tuple(range(6, 41))  # PLAN §0：006–040 才 confirm
MIN_CONFIRM_N = value("erp_min_confirm_n")

RAW_SFREQ_HZ = 1024.0  # ERP CORE 论文
ANALYSIS_SFREQ_HZ = value("erp_resample_hz")  # ERP CORE 论文
BANDPASS_HZ = tuple(value("eeg_bandpass_hz"))  # Eye-BCI fetch_prep 同一调用
SCALP_30 = (  # ERP CORE 论文 §2.3，逐字
    "FP1",
    "F3",
    "F7",
    "FC3",
    "C3",
    "C5",
    "P3",
    "P7",
    "P9",
    "PO7",
    "PO3",
    "O1",
    "Oz",
    "Pz",
    "CPz",
    "FP2",
    "Fz",
    "F4",
    "F8",
    "FC4",
    "FCz",
    "Cz",
    "C4",
    "C6",
    "P4",
    "P8",
    "P10",
    "PO8",
    "PO4",
    "O2",
)
EOG_RAW_CHANNELS = ("HEOG_left", "HEOG_right", "VEOG_lower")  # ERP CORE 论文
REFERENCE_CHANNELS = ("P9", "P10")  # ERP CORE 论文，平均参考
HEOG_BIPOLAR = ("HEOG_left", "HEOG_right")  # left − right（ERP CORE 原定义）
VEOG_BLINK_POSITIVE = ("FP2", "VEOG_lower")  # FP2 − VEOG_lower（眨眼为正）
ERP_CHANNEL = "Pz"
EPOCH_TMIN_S, EPOCH_TMAX_S = -0.2, 0.8
BASELINE_S = tuple(value("erp_baseline_s"))  # ERP CORE 论文
MEASURE_S = value("erp_measure_s")
STIMULUS_EVENT_SHIFT_S = value("erp_stimulus_shift_s")
STIMULUS_CODES = frozenset(
    10 * a + b for a in range(1, 6) for b in range(1, 6)
)
TARGET_CODES = frozenset({11, 22, 33, 44, 55})
RESPONSE_CORRECT, RESPONSE_INCORRECT = 201, 202
RESPONSE_WINDOW_S = tuple(value("erp_response_window_s"))  # ERP CORE 论文
TASK_NAME = "P3"

EVENT_ARMS = (
    "independent_eog",
    "uniform",
    "guarded",
    "circular",
)  # amend §B.3 臂集里的事件臂
CO_PRIMARIES = (
    # (名称, 左臂, 右臂, 预测方向 None=双侧不设方向 / "negative")
    ("P1_construction", "guarded", "uniform", None),  # PLAN v1.1 原 primary
    ("P2_supervision", "independent_eog", "uniform", "negative"),  # amend v1.3 §B.1
)
EXPLORATORY_SECONDARIES = (  # 无判决、不进 Holm 族
    (
        "S1_guarded_minus_random_rank",
        "guarded",
        "random_rank",
    ),
    ("S2_independent_eog_minus_raw", "independent_eog", "raw"),
    ("S3_random_rank_minus_uniform", "random_rank", "uniform"),
)
EXIT_SUPPORTED = (
    "支持：通过 Holm 校正（方向明确且 CI 不完全落在 [-0.01, 0.01] 内）—— analysis plan amendment v1.3, section B.3；"
    "方向明确 = Holm 校正后 p < 0.05 且 subject-bootstrap 95% CI 排除 0（P2 另要求 CI 完全 < 0）"
)
EXIT_REFUTED = (
    "否定：95% CI 完全落在预注册等价带 [-0.01, 0.01] 内，"
    "或（仅 P2）CI 完全落在预测方向的反侧；在 amend §B.3 语义下与「无结论」同属「不过」"
)
EXIT_INCONCLUSIVE = "无结论：其余情形；一律不得写成「已证明无差异」"
HIERARCHY_RULE = (
    "只有至少一个共同主端点判「支持」才检验 P3 保真门；两个都不过 ⇒ 不检验保真门、不写任何 confirm 措辞"
    " (analysis plan amendment v1.3, section B.3)"
)
RETENTION_RULE = (
    "cleaned − raw 的 Pz target−standard 300–600 ms 均幅：lower 95% CI > −0.63 µV 且单侧 p < 0.05 才通过"
    " (prespecified ERP CORE margin)"
)
STATUS_CONFIRM = "CONFIRMATORY_PREREGISTERED_UNTOUCHED_EXTERNAL_ERP_CORE_P3_006_040"
STATUS_SELFTEST = "SELFTEST_SYNTHETIC_NOT_SCIENTIFIC"
CODE_DEPENDENCIES = (
    "scripts/run_erpcore_confirm.py",
    "scripts/erpcore_io_check.py",
    "src/eval/attribution.py",
) + R0011.CODE_DEPENDENCIES

# 自测预算（只在 --selftest 下生效；真实运行拒绝任何缩减）
SELFTEST_SEEDS = EVENT_SEEDS[:2]
SELFTEST_PERMUTATIONS = 20
SELFTEST_IO_TRIALS = 40
SELFTEST_CONFIRM_TRIALS = 60
SELFTEST_CONFIRM_SUBJECTS = tuple(range(6, 14))  # sub-006..013，其中 013 由排除清单排掉


def k_from_channel_count(n_channels: int) -> int:
    """PLAN §0 冻结规则：k = max(1, round(6·C/46))，并断言 k < C。"""
    k = max(value("k_minimum"), int(round(K_RULE_NUMERATOR * n_channels / K_RULE_DENOMINATOR)))
    if not k < n_channels:
        raise ValueError(f"k={k} must be smaller than C={n_channels}")
    return k


# ---------------------------------------------------------------------------
# 输入格式（按公开文档：ERP CORE 论文 + OSF etdkz 目录结构 + MOABB 描述）
# ---------------------------------------------------------------------------
def discover_subject_file(root: Path, subject: int) -> Path:
    """在 raw EEGLAB 布局与 BIDS 布局里找该被试的 P3 记录文件。"""
    tag = f"sub-{subject:03d}"
    candidates = (
        root / str(subject) / f"{subject}_{TASK_NAME}.set",
        root / f"{subject}_{TASK_NAME}.set",
        root / tag / "eeg" / f"{tag}_task-{TASK_NAME}_eeg.set",
        root / tag / "eeg" / f"{tag}_task-{TASK_NAME}_eeg.vhdr",
        root / tag / f"{tag}_task-{TASK_NAME}_eeg.set",
        root / tag / f"{tag}_task-{TASK_NAME}_eeg.vhdr",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no {TASK_NAME} file for subject {subject} under {root}")


def companion_files(path: Path) -> list[Path]:
    """记录文件及其同前缀伴随文件（.fdt / .eeg / .vmrk / _events.tsv / _channels.tsv）。"""
    name = path.name
    prefix = name.split("_eeg")[0] if "_eeg" in name else path.stem
    return sorted(file for file in path.parent.glob(f"{prefix}*") if file.is_file())


def read_raw_erpcore(path: Path):
    """按后缀选 MNE 读法；兼容两份官方分发。"""
    import mne

    suffix = path.suffix.lower()
    if suffix == ".set":
        return mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    raise ValueError(f"unsupported ERP CORE file type: {path}")


_INT_RE = re.compile(r"(\d+)(?!.*\d)")


def parse_event_code(text: object) -> int | None:
    """取描述串里最后一个整数（'11'、'Stimulus/S 11'、'stimulus/target/11' 都认）。"""
    match = _INT_RE.search(str(text))
    return int(match.group(1)) if match else None


def extract_events(raw, path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """事件时刻（秒，记录时钟）与整数码；BIDS `_events.tsv` 优先，否则用文件内 annotations。"""
    tsv = path.parent / (path.name.split("_eeg")[0] + "_events.tsv")
    if "_eeg" in path.name and tsv.is_file():
        import pandas as pd

        table = pd.read_csv(tsv, sep="\t")
        if "onset" not in table.columns:
            raise ValueError(f"{tsv} lacks an 'onset' column")
        column = "value" if "value" in table.columns else "trial_type"
        codes = [parse_event_code(value) for value in table[column].tolist()]
        times = table["onset"].to_numpy(dtype=np.float64)
        source = f"events_tsv:{column}"
    else:
        times = np.asarray(raw.annotations.onset, dtype=np.float64)
        codes = [parse_event_code(value) for value in raw.annotations.description]
        source = "annotations"
    keep = np.array([code is not None for code in codes], dtype=bool)
    times = times[keep]
    codes_array = np.array([code for code in codes if code is not None], dtype=np.int64)
    order = np.argsort(times, kind="stable")
    return times[order], codes_array[order], source


@dataclass(frozen=True)
class P3Record:
    """一名被试的机械读取结果（未滤波、未重参考；io_check 也只走到这一层）。"""

    subject: int
    source: Path
    files: tuple[str, ...]
    sfreq_raw: float
    ch_names: tuple[str, ...]
    event_source: str
    stimulus_times: np.ndarray  # 已加 LCD 时移
    stimulus_codes: np.ndarray
    is_target: np.ndarray
    is_correct: np.ndarray
    response_times: np.ndarray
    response_codes: np.ndarray
    raw: object


def classify_events(times: np.ndarray, codes: np.ndarray) -> dict:
    """刺激 / 反应分流，并按 ERP CORE 反应窗判正确。"""
    is_stimulus = np.array([int(code) in STIMULUS_CODES for code in codes], dtype=bool)
    is_response = np.array(
        [int(code) in (RESPONSE_CORRECT, RESPONSE_INCORRECT) for code in codes],
        dtype=bool,
    )
    stimulus_times = times[is_stimulus] + STIMULUS_EVENT_SHIFT_S
    stimulus_codes = codes[is_stimulus]
    response_times = times[is_response]
    response_codes = codes[is_response]
    is_correct = np.zeros(len(stimulus_times), dtype=bool)
    for index, onset in enumerate(stimulus_times):
        lower, upper = onset + RESPONSE_WINDOW_S[0], onset + RESPONSE_WINDOW_S[1]
        hits = np.flatnonzero((response_times > lower) & (response_times <= upper))
        if len(hits) and int(response_codes[hits[0]]) == RESPONSE_CORRECT:
            is_correct[index] = True
    return {
        "stimulus_times": stimulus_times,
        "stimulus_codes": stimulus_codes,
        "is_target": np.array(
            [int(code) in TARGET_CODES for code in stimulus_codes], dtype=bool
        ),
        "is_correct": is_correct,
        "response_times": response_times,
        "response_codes": response_codes,
        "unrecognised_codes": sorted(
            {int(code) for code in codes[~is_stimulus & ~is_response]}
        ),
    }


def load_erpcore_p3_subject(root: Path, subject: int) -> P3Record:
    """机械读取：文件、采样率、通道、事件。不滤波、不重参考、不算任何终点。"""
    path = discover_subject_file(root, subject)
    raw = read_raw_erpcore(path)
    names = tuple(str(name) for name in raw.ch_names)
    missing = [name for name in SCALP_30 + EOG_RAW_CHANNELS if name not in names]
    if missing:
        raise ValueError(f"subject {subject}: required channels missing {missing}")
    if abs(float(raw.info["sfreq"]) - RAW_SFREQ_HZ) > 1e-6:
        raise ValueError(
            f"subject {subject}: sfreq {raw.info['sfreq']} != {RAW_SFREQ_HZ}"
        )
    times, codes, source = extract_events(raw, path)
    events = classify_events(times, codes)
    if len(events["stimulus_times"]) == 0:
        raise ValueError(f"subject {subject}: no stimulus events recognised")
    return P3Record(
        subject=subject,
        source=path,
        files=tuple(str(file) for file in companion_files(path)),
        sfreq_raw=float(raw.info["sfreq"]),
        ch_names=names,
        event_source=source,
        stimulus_times=events["stimulus_times"],
        stimulus_codes=events["stimulus_codes"],
        is_target=events["is_target"],
        is_correct=events["is_correct"],
        response_times=events["response_times"],
        response_codes=events["response_codes"],
        raw=raw,
    )


# ---------------------------------------------------------------------------
# 预处理与 seed 无关的被试装配（Stage A；不读任何终点）
# ---------------------------------------------------------------------------
def prepare_subject(record: P3Record) -> dict:
    """滤波 → 重采样 → P9/P10 参考 → 正确试次 epoch → EOG 事件 → Σ_task / 回归正规方程。"""
    raw = record.raw.copy().pick(list(SCALP_30 + EOG_RAW_CHANNELS))
    raw.filter(BANDPASS_HZ[0], BANDPASS_HZ[1], verbose="ERROR")
    raw.resample(ANALYSIS_SFREQ_HZ, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    data = raw.get_data() * 1e6  # V → µV
    index = {name: position for position, name in enumerate(raw.ch_names)}
    scalp = data[[index[name] for name in SCALP_30]]
    reference = np.mean(
        [scalp[SCALP_30.index(name)] for name in REFERENCE_CHANNELS], axis=0
    )
    scalp = scalp - reference[None, :]
    heog = data[index[HEOG_BIPOLAR[0]]] - data[index[HEOG_BIPOLAR[1]]]
    veog = data[index[VEOG_BLINK_POSITIVE[0]]] - data[index[VEOG_BLINK_POSITIVE[1]]]
    eog = np.vstack((heog, veog))

    n_times = int(round((EPOCH_TMAX_S - EPOCH_TMIN_S) * fs))
    starts, labels, kept = [], [], []
    for position, onset in enumerate(record.stimulus_times):
        if not record.is_correct[position]:
            continue
        first = int(round((onset + EPOCH_TMIN_S) * fs))
        if first < 0 or first + n_times > scalp.shape[1]:
            continue
        starts.append(first)
        labels.append(int(record.is_target[position]))
        kept.append(position)
    if len(starts) < value("erp_min_correct_stimuli"):
        raise ValueError("fewer than five usable correct trials")
    first_samples = np.array(starts, dtype=int)
    epochs = np.stack([scalp[:, a : a + n_times] for a in first_samples])
    eog_epochs = np.stack([eog[:, a : a + n_times] for a in first_samples])
    start_times = first_samples / fs
    task_windows = np.column_stack((start_times, start_times + n_times / fs))

    eog_times = np.sort(
        np.concatenate(
            (
                detect_eog_event_times(veog, fs),
                detect_eog_event_times(heog, fs),
                detect_eog_event_times(-heog, fs),
            )
        )
    )
    return {
        "subject": record.subject,
        "fs": fs,
        "epochs": epochs,
        "eog_epochs": eog_epochs,
        "y_task": np.array(labels, dtype=np.int64),
        "start_times": start_times,
        "task_windows": task_windows,
        "eog_times": eog_times,
        "scalp_continuous": scalp,
        "eog_continuous": eog,
        "n_stimuli": int(len(record.stimulus_times)),
        "n_correct": int(np.sum(record.is_correct)),
        "n_epochs": int(len(first_samples)),
        "n_target_epochs": int(np.sum(labels)),
    }


def seed_independent_pieces(prepared: dict) -> dict:
    """Σ_task（类条件）与 LS-EOG 回归的正规方程（只依赖该被试数据，不依赖 seed）。"""
    sigma_task = class_conditional_cov(prepared["epochs"], prepared["y_task"])
    eog = prepared["eog_continuous"]
    scalp = prepared["scalp_continuous"]
    return {
        "sigma_task": sigma_task,
        "eog_gram": eog @ eog.T,
        "eog_cross": eog @ scalp.T,
    }


def seed_event_arms(prepared: dict, event_seed: int) -> dict:
    """该被试在一个 seed 下的四个事件臂 Σ_ocular、探针标签与分组；失败抛 ValueError（机械排除）。"""
    subject_tag = f"sub-{prepared['subject']:03d}"
    arms = build_shared_audit_event_arms(
        prepared["eog_times"],
        prepared[
            "eog_times"
        ],  # 无 fp1_derived 臂：占位以满足 count-matching 接口（该输出被丢弃）
        prepared["task_windows"],
        half_window_s=HALF_WINDOW_S,
        seed=derive_session_seed(event_seed, subject_tag, TASK_NAME),
    )
    covariances, counts = {}, {}
    for name in EVENT_ARMS:
        covariance, count = blink_cov(
            prepared["scalp_continuous"],
            prepared["fs"],
            arms[name].event_times,
            half_win_s=HALF_WINDOW_S,
        )
        if count != len(arms[name].event_times):
            raise ValueError("event geometry produced truncated segments")
        if count < MIN_BLINK_SEG:
            raise ValueError(f"insufficient events: {count} < {MIN_BLINK_SEG}")
        covariances[name] = covariance
        counts[name] = int(count)
    window_s = EPOCH_TMAX_S - EPOCH_TMIN_S
    y_ocular = blink_labels(
        prepared["start_times"], window_s, arms["independent_eog"].event_times
    )
    if not np.array_equal(np.unique(y_ocular), np.array([0, 1])):
        raise ValueError("single-class probe labels")
    session_ids = np.array([TASK_NAME] * len(y_ocular))
    return {
        "sigma_ocular": covariances,
        "n_events": counts,
        "y_ocular": y_ocular,
        "groups": blocked_group_ids(session_ids),
        "session_ids": session_ids,
    }


# ---------------------------------------------------------------------------
# LOSO 拟合与被试级评估（Stage B；每个 worker 处理一名被试的全部 seed）
# ---------------------------------------------------------------------------
def fit_loso_models(
    event_seed: int,
    target: int,
    subjects: list[int],
    pieces: dict[int, dict],
    seed_arms: dict[int, dict[int, dict]],
    k: int,
) -> tuple[dict, np.ndarray, dict[str, str]]:
    others = [subject for subject in subjects if subject != target]
    task_covariance = np.mean(
        [R0011._normalized_trace(pieces[s]["sigma_task"]) for s in others], axis=0
    )
    ocular_covariances = {
        arm: np.mean(
            [
                R0011._normalized_trace(seed_arms[s][event_seed]["sigma_ocular"][arm])
                for s in others
            ],
            axis=0,
        )
        for arm in EVENT_ARMS
    }
    models = fit_matched_projections(ocular_covariances, task_covariance, n_remove=k)
    gram = np.sum([pieces[s]["eog_gram"] for s in others], axis=0)
    cross = np.sum([pieces[s]["eog_cross"] for s in others], axis=0)
    regression = np.linalg.solve(gram, cross)  # (2, C)
    hashes = {arm: R0011._array_sha256(model.filters_) for arm, model in models.items()}
    hashes["eog_regression"] = R0011._array_sha256(regression)
    return models, regression, hashes


def p3_mean_amplitude(epochs: np.ndarray, y_task: np.ndarray, fs: float) -> float:
    """Pz、基线 −200–0 ms、300–600 ms 均幅、target − standard（µV）。"""
    channel = SCALP_30.index(ERP_CHANNEL)
    n_times = epochs.shape[2]
    times = np.arange(n_times) / fs + EPOCH_TMIN_S
    baseline = (times >= BASELINE_S[0]) & (times < BASELINE_S[1])
    measure = (times >= MEASURE_S[0]) & (times < MEASURE_S[1])
    trace = epochs[:, channel, :]
    per_epoch = trace[:, measure].mean(axis=1) - trace[:, baseline].mean(axis=1)
    return float(per_epoch[y_task == 1].mean() - per_epoch[y_task == 0].mean())


def evaluate_subject(task: dict) -> dict:
    """一名被试 × 全部 seed × 全部臂：探针 L 与 P3 均幅。复用相同的计数匹配分析探针。"""
    epochs = task["epochs"]
    eog_epochs = task["eog_epochs"]
    fs = task["fs"]
    y_task = task["y_task"]
    subject_index = task["subject_index"]
    arms = task["arms"]
    records = {}
    for event_seed in task["event_seeds"]:
        seed_payload = task["per_seed"][event_seed]
        models = seed_payload["models"]
        regression = seed_payload["regression"]
        random_matrix = fixed_rank_random_projection(
            epochs.shape[1],
            task["k"],
            seed=derive_session_seed(event_seed, f"random_rank{task['k']}"),
        )
        transformed = {
            "raw": epochs,
            "eog_regression": epochs - np.einsum("kc,nkt->nct", regression, eog_epochs),
            **{arm: models[arm].transform(epochs) for arm in EVENT_ARMS},
            "random_rank": R0011._apply_matrix(random_matrix, epochs),
        }
        y_ocular = seed_payload["y_ocular"]
        groups = seed_payload["groups"]
        session_ids = seed_payload["session_ids"]
        fold_seed = event_seed + subject_index * 100
        probes, amplitudes = {}, {}
        common_folds = None
        for arm_index, arm in enumerate(arms):
            result = empirical_null_probe(
                transformed[arm],
                y_ocular,
                groups,
                session_ids,
                n_splits=len(np.unique(groups)),
                n_permutations=task["n_permutations"],
                seed=event_seed + subject_index * 100 + arm_index,
                fold_seed=fold_seed,
            )
            folds = result["fold_test_indices"]
            if common_folds is None:
                common_folds = folds
            elif folds != common_folds:
                raise RuntimeError("evaluation arms did not share identical test folds")
            probes[arm] = R0011._compact_probe(result)
            amplitudes[arm] = p3_mean_amplitude(transformed[arm], y_task, fs)
        records[event_seed] = {
            "probes": probes,
            "p3_mean_amplitude_uv": amplitudes,
            "n_events": seed_payload["n_events"],
            "n_positive_epochs": int(np.sum(y_ocular)),
            "fold_test_indices": common_folds,
            "random_projection_sha256": R0011._array_sha256(random_matrix),
            "filter_sha256": seed_payload["filter_sha256"],
        }
    return {"subject": task["subject"], "seeds": records}


# ---------------------------------------------------------------------------
# 统计：sign-flip、bootstrap、Holm、三出口、保真门
# ---------------------------------------------------------------------------
def signflip_test(differences: np.ndarray, *, seed: int) -> dict:
    """PLAN §6：subject-level sign-flip；n≤20 枚举全部符号，n>20 用 100,000 次 Monte Carlo；双侧。"""
    values = np.asarray(differences, dtype=np.float64)
    n = len(values)
    observed = float(values.mean())
    threshold = abs(observed) - 1e-12
    if n <= SIGNFLIP_EXACT_MAX_N:
        total = 1 << n
        bits = np.arange(n, dtype=np.int64)
        count = 0
        chunk = 1 << 16
        for start in range(0, total, chunk):
            codes = np.arange(start, min(start + chunk, total), dtype=np.int64)
            signs = ((codes[:, None] >> bits[None, :]) & 1) * 2 - 1
            count += int(np.sum(np.abs((signs * values).mean(axis=1)) >= threshold))
        return {
            "observed_mean": observed,
            "p_two_sided": count / total,
            "method": "exact_enumeration",
            "n": n,
            "n_resamples": int(total),
        }
    rng = np.random.default_rng(seed)
    count = 0
    remaining = SIGNFLIP_MONTE_CARLO
    while remaining > 0:
        size = min(remaining, 10_000)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, n))
        count += int(np.sum(np.abs((signs * values).mean(axis=1)) >= threshold))
        remaining -= size
    return {
        "observed_mean": observed,
        "p_two_sided": (count + 1) / (SIGNFLIP_MONTE_CARLO + 1),
        "method": "monte_carlo",
        "n": n,
        "n_resamples": SIGNFLIP_MONTE_CARLO,
        "seed": int(seed),
    }


def holm(p_values: dict[str, float], alpha: float) -> dict[str, dict]:
    """与眼动锁定能量分析的 `_holm` 逐字相同（自测里与之交叉比对）。"""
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


def verdict(mean_ci95: list[float], predicted: str | None, holm_rejected: bool) -> str:
    """三出口，判据见 EXIT_* 常量。"""
    lower, upper = mean_ci95
    inside_band = lower >= -EQUIVALENCE_BAND and upper <= EQUIVALENCE_BAND
    excludes_zero = lower > 0.0 or upper < 0.0
    if predicted == "negative":
        direction_ok, wrong_side = upper < 0.0, lower > 0.0
    else:
        direction_ok, wrong_side = excludes_zero, False
    if holm_rejected and direction_ok and not inside_band:
        return "支持"
    if inside_band or wrong_side:
        return "否定"
    return "无结论"


def contrast_summary(
    differences: np.ndarray, subjects: list[int], *, seed: int
) -> dict:
    """配对差统计和符号翻转 p 值。"""
    inference = subject_cluster_inference(
        differences, seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES
    )
    flip = signflip_test(differences, seed=seed)
    return {
        **inference,
        "signflip": flip,
        "n_negative": int(np.sum(differences < 0.0)),
        "n_positive": int(np.sum(differences > 0.0)),
        "per_subject": {
            f"sub-{s:03d}": float(d) for s, d in zip(subjects, differences, strict=True)
        },
    }


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def script_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    return {
        "run_erpcore_confirm.py": R0011._sha256(here),
        "erpcore_io_check.py": R0011._sha256(here.with_name("erpcore_io_check.py")),
    }


def verify_freeze_record(record_path: Path) -> dict:
    """把两份脚本的运行时 sha256 与冻结记录逐位比对；任何不一致即拒绝运行。"""
    if not record_path.is_file():
        raise RuntimeError(f"freeze record missing: {record_path}")
    text = record_path.read_text(encoding="utf-8")
    expected = {}
    for name in ("run_erpcore_confirm.py", "erpcore_io_check.py"):
        match = re.search(rf"([0-9a-f]{{64}})\s+\S*{re.escape(name)}\b", text)
        if match is None:
            raise RuntimeError(f"freeze record has no sha256 line for {name}")
        expected[name] = match.group(1)
    actual = script_hashes()
    for name, digest in expected.items():
        if actual[name] != digest:
            raise RuntimeError(
                f"{name} drifted from the frozen record: {actual[name]} != {digest}; "
                "use the matching release files"
            )
    return {
        "record": str(record_path),
        "record_sha256": R0011._sha256(record_path),
        "verified": expected,
    }


def load_official_exclusions(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("paradigm") != TASK_NAME:
        raise ValueError(
            f"official exclusions file is not for {TASK_NAME}: {payload.get('paradigm')}"
        )
    excluded = sorted(int(value) for value in payload["excluded_subjects"])
    return {
        "path": str(path),
        "sha256": R0011._sha256(path),
        "excluded_subjects": excluded,
        "source_file": payload.get("source_file"),
        "source_sha256": payload.get("source_sha256"),
    }


def verify_manifest(manifest_path: Path, root: Path, files: list[str]) -> dict:
    """PLAN §2：任何主终点读取前，单文件 hash 须已冻结在 data_manifest.json 里并逐位相符。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    listed = manifest.get("files", {})
    checked = {}
    for file in files:
        relative = str(Path(file).resolve().relative_to(root.resolve()))
        if relative not in listed:
            raise RuntimeError(f"{relative} is not in the frozen data manifest")
        digest = R0011._sha256(Path(file))
        if digest != listed[relative]["sha256"]:
            raise RuntimeError(f"{relative} sha256 drifted from the frozen manifest")
        checked[relative] = digest
    return {
        "path": str(manifest_path),
        "sha256": R0011._sha256(manifest_path),
        "files_checked": checked,
    }


def write_data_manifest(
    root: Path,
    subjects: tuple[int, ...] | list[int],
    out_path: Path,
    *,
    source: str,
    version: str,
    license_text: str,
    download_date: str,
) -> dict:
    """逐文件 sha256 + 大小（纯 I/O；io_check 调用它生成 PLAN §2 要求的 manifest）。"""
    files = {}
    for subject in subjects:
        try:
            path = discover_subject_file(root, subject)
        except FileNotFoundError:
            continue
        for file in companion_files(path):
            files[str(file.resolve().relative_to(root.resolve()))] = {
                "sha256": R0011._sha256(file),
                "size": file.stat().st_size,
            }
    for extra in sorted(root.glob("*")):
        if extra.is_file() and extra.suffix.lower() in {
            ".tsv",
            ".json",
            ".xlsx",
            ".txt",
            ".md",
        }:
            files[extra.name] = {
                "sha256": R0011._sha256(extra),
                "size": extra.stat().st_size,
            }
    payload = {
        "dataset": f"ERP CORE {TASK_NAME}",
        "source": source,
        "version": version,
        "license": license_text,
        "download_date": download_date,
        "root": str(root.resolve()),
        "n_files": len(files),
        "files": files,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_confirm(
    root: Path,
    out_path: Path,
    *,
    manifest_path: Path,
    exclusions_path: Path,
    workers: int,
    freeze_record: Path | None,
    event_seeds: tuple[int, ...] = EVENT_SEEDS,
    n_permutations: int = N_PERMUTATIONS,
    confirm_subjects: tuple[int, ...] = CONFIRM_SUBJECTS,
    min_confirm_n: int = MIN_CONFIRM_N,
    selftest: bool = False,
) -> dict:
    started = time.time()
    if not selftest:
        if event_seeds != EVENT_SEEDS or n_permutations != N_PERMUTATIONS:
            raise ValueError(
                "the frozen scientific run requires all 20 seeds and 1000 permutations"
            )
        if confirm_subjects != CONFIRM_SUBJECTS or min_confirm_n != MIN_CONFIRM_N:
            raise ValueError(
                "the frozen scientific run requires subjects 006–040 and N >= 30"
            )
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    freeze = None if selftest else verify_freeze_record(freeze_record)
    exclusions = load_official_exclusions(exclusions_path)
    candidates = [
        s for s in confirm_subjects if s not in set(exclusions["excluded_subjects"])
    ]
    if any(s in IO_ONLY_SUBJECTS for s in candidates):
        raise RuntimeError("I/O-only subjects 001–005 must never enter the confirm set")

    # Stage A：读取 + 装配 + 机械排除。不读任何终点。
    prepared, pieces, seed_arms, subject_log, read_files = {}, {}, {}, {}, []
    for subject in candidates:
        try:
            record = load_erpcore_p3_subject(root, subject)
            read_files.extend(record.files)
            data = prepare_subject(record)
            arms_by_seed = {seed: seed_event_arms(data, seed) for seed in event_seeds}
        except (ValueError, FileNotFoundError) as exc:
            subject_log[subject] = {
                "included": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
            print(f"sub-{subject:03d} excluded mechanically: {exc}", flush=True)
            continue
        prepared[subject] = data
        pieces[subject] = seed_independent_pieces(data)
        seed_arms[subject] = arms_by_seed
        subject_log[subject] = {
            "included": True,
            "n_stimuli": data["n_stimuli"],
            "n_correct": data["n_correct"],
            "n_epochs": data["n_epochs"],
            "n_target_epochs": data["n_target_epochs"],
            "n_eog_events_detected": int(len(data["eog_times"])),
            "event_source": record.event_source,
            "files": list(record.files),
        }
        print(f"sub-{subject:03d} prepared: {data['n_epochs']} epochs", flush=True)
    subjects = sorted(prepared)
    n_confirm = len(subjects)
    if n_confirm < min_confirm_n:
        raise RuntimeError(
            f"confirm N = {n_confirm} < {min_confirm_n}: confirmatory interpretation stopped before any "
            "endpoint was read under the ERP CORE plan; no metrics written"
        )
    manifest = verify_manifest(manifest_path, root, read_files)
    n_channels = prepared[subjects[0]]["epochs"].shape[1]
    if n_channels != len(SCALP_30):
        raise RuntimeError("channel count drifted from the frozen 30-channel montage")
    k = k_from_channel_count(n_channels)
    arms = ("raw", "eog_regression", *EVENT_ARMS, "random_rank")

    # LOSO 算子：每 seed × 每被试，只用其余被试
    tasks = []
    for subject_index, subject in enumerate(subjects):
        per_seed = {}
        for seed in event_seeds:
            models, regression, hashes = fit_loso_models(
                seed, subject, subjects, pieces, seed_arms, k
            )
            per_seed[seed] = {
                "models": models,
                "regression": regression,
                "filter_sha256": hashes,
                "y_ocular": seed_arms[subject][seed]["y_ocular"],
                "groups": seed_arms[subject][seed]["groups"],
                "session_ids": seed_arms[subject][seed]["session_ids"],
                "n_events": seed_arms[subject][seed]["n_events"],
            }
        tasks.append(
            {
                "subject": subject,
                "subject_index": subject_index,
                "epochs": prepared[subject]["epochs"],
                "eog_epochs": prepared[subject]["eog_epochs"],
                "fs": prepared[subject]["fs"],
                "y_task": prepared[subject]["y_task"],
                "arms": arms,
                "k": k,
                "event_seeds": tuple(event_seeds),
                "n_permutations": n_permutations,
                "per_seed": per_seed,
            }
        )
    for subject in subjects:  # 连续数据用完即弃，减小 pickling 体积
        prepared[subject].pop("scalp_continuous", None)
        prepared[subject].pop("eog_continuous", None)

    # Stage B：终点
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for done, result in enumerate(executor.map(evaluate_subject, tasks), 1):
            results[result["subject"]] = result["seeds"]
            print(
                f"subject {done:02d}/{n_confirm} sub-{result['subject']:03d} complete",
                flush=True,
            )

    per_subject = []
    for subject in subjects:
        seeds = results[subject]
        per_subject.append(
            {
                "subject": f"sub-{subject:03d}",
                "mean_seed_auroc_excess_by_arm": {
                    arm: float(
                        np.mean(
                            [
                                seeds[s]["probes"][arm]["auroc_excess"]
                                for s in event_seeds
                            ]
                        )
                    )
                    for arm in arms
                },
                "mean_seed_p3_mean_amplitude_uv_by_arm": {
                    arm: float(
                        np.mean(
                            [seeds[s]["p3_mean_amplitude_uv"][arm] for s in event_seeds]
                        )
                    )
                    for arm in arms
                },
                "per_seed_guarded_minus_uniform": [
                    float(
                        seeds[s]["probes"]["guarded"]["auroc_excess"]
                        - seeds[s]["probes"]["uniform"]["auroc_excess"]
                    )
                    for s in event_seeds
                ],
                "per_seed_independent_eog_minus_uniform": [
                    float(
                        seeds[s]["probes"]["independent_eog"]["auroc_excess"]
                        - seeds[s]["probes"]["uniform"]["auroc_excess"]
                    )
                    for s in event_seeds
                ],
            }
        )

    def arm_means(arm: str, key: str) -> np.ndarray:
        return np.array([item[key][arm] for item in per_subject], dtype=np.float64)

    co_primaries, raw_p = {}, {}
    for name, left, right, predicted in CO_PRIMARIES:
        differences = arm_means(left, "mean_seed_auroc_excess_by_arm") - arm_means(
            right, "mean_seed_auroc_excess_by_arm"
        )
        summary = contrast_summary(differences, subjects, seed=SIGNFLIP_SEED)
        summary.update(
            {
                "contrast": f"L_{left} - L_{right}",
                "predicted_direction": predicted or "two-sided, no favoured direction",
            }
        )
        co_primaries[name] = summary
        raw_p[name] = summary["signflip"]["p_two_sided"]
    adjusted = holm(raw_p, FAMILY_ALPHA)
    for name, _, _, predicted in CO_PRIMARIES:
        co_primaries[name]["holm"] = adjusted[name]
        co_primaries[name]["verdict"] = verdict(
            co_primaries[name]["mean_ci95"], predicted, adjusted[name]["rejected"]
        )
    supported = [
        name
        for name, _, _, _ in CO_PRIMARIES
        if co_primaries[name]["verdict"] == "支持"
    ]

    secondaries = {}
    for name, left, right in EXPLORATORY_SECONDARIES:
        differences = arm_means(left, "mean_seed_auroc_excess_by_arm") - arm_means(
            right, "mean_seed_auroc_excess_by_arm"
        )
        secondaries[name] = {
            **subject_cluster_inference(
                differences, seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES
            ),
            "contrast": f"L_{left} - L_{right}",
            "scope": "exploratory, no verdict, outside the Holm family",
        }

    def retention_block() -> dict:
        raw_amp = arm_means("raw", "mean_seed_p3_mean_amplitude_uv_by_arm")
        block = {}
        for arm in arms:
            if arm == "raw":
                continue
            differences = (
                arm_means(arm, "mean_seed_p3_mean_amplitude_uv_by_arm") - raw_amp
            )
            stats = task_noninferiority(
                differences,
                margin=RETENTION_MARGIN_UV,
                seed=BOOTSTRAP_SEED,
                n_resamples=BOOTSTRAP_RESAMPLES,
            )
            block[arm] = {
                **stats,
                "gate_passed": bool(
                    stats["mean_ci95"][0] > -RETENTION_MARGIN_UV
                    and stats["noninferiority_p"] < RETENTION_ALPHA
                ),
                "per_subject": {
                    f"sub-{s:03d}": float(d)
                    for s, d in zip(subjects, differences, strict=True)
                },
            }
        return {
            "rule": RETENTION_RULE,
            "raw_p3_mean_amplitude_uv": {
                "mean": float(raw_amp.mean()),
                "per_subject": {
                    f"sub-{s:03d}": float(v)
                    for s, v in zip(subjects, raw_amp, strict=True)
                },
            },
            "by_arm": block,
        }

    gate_open = bool(supported)
    retention = (
        retention_block()
        if gate_open
        else {
            "rule": RETENTION_RULE,
            "tested": False,
            "reason": "hierarchical gate closed: no co-primary supported",
        }
    )
    confirm_wording = False
    if gate_open:
        contrast_arms = {name: (left, right) for name, left, right, _ in CO_PRIMARIES}
        confirm_wording = all(
            retention["by_arm"][arm]["gate_passed"]
            for name in supported
            for arm in contrast_arms[name]
        )
    forced = retention_block() if selftest and not gate_open else None

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_SELFTEST if selftest else STATUS_CONFIRM,
        "plan_hash": PLAN_HASH,
        "plan_amend_sha256": PLAN_AMEND_SHA256,
        "design": {
            "arms": list(arms),
            "confirm_subjects_planned": list(confirm_subjects),
            "io_only_subjects": list(IO_ONLY_SUBJECTS),
            "official_exclusions": exclusions,
            "confirm_subjects_analysed": [f"sub-{s:03d}" for s in subjects],
            "n_confirm": n_confirm,
            "min_confirm_n": min_confirm_n,
            "event_seeds": list(event_seeds),
            "n_permutations_per_subject_arm": n_permutations,
            "selected_k": k,
            "k_rule": f"k = max(1, round({K_RULE_NUMERATOR}*C/{K_RULE_DENOMINATOR})), C = {n_channels}",
            "common_channels": list(SCALP_30),
            "reference": list(REFERENCE_CHANNELS),
            "eog_event_sources": [
                "FP2 - VEOG_lower (blink positive)",
                "HEOG_left - HEOG_right (+)",
                "-(HEOG_left - HEOG_right) (+)",
            ],
            "bandpass_hz": list(BANDPASS_HZ),
            "analysis_sfreq_hz": ANALYSIS_SFREQ_HZ,
            "epoch_s": [EPOCH_TMIN_S, EPOCH_TMAX_S],
            "baseline_s": list(BASELINE_S),
            "measure_s": list(MEASURE_S),
            "erp_channel": ERP_CHANNEL,
            "stimulus_event_shift_s": STIMULUS_EVENT_SHIFT_S,
            "half_window_s": HALF_WINDOW_S,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "signflip_seed": SIGNFLIP_SEED,
            "family_alpha": FAMILY_ALPHA,
            "n_comparisons": len(CO_PRIMARIES),
            "equivalence_band": EQUIVALENCE_BAND,
            "retention_margin_uv": RETENTION_MARGIN_UV,
            "operator_fitting": "leave-one-subject-out over the analysed confirm subjects",
            "primary_estimand": "mean_seed(L_left - L_right) per subject, subject is n; L = empirical-null-corrected directional blocked-CV AUROC excess",
            "exits": {
                "支持": EXIT_SUPPORTED,
                "否定": EXIT_REFUTED,
                "无结论": EXIT_INCONCLUSIVE,
            },
            "hierarchy": HIERARCHY_RULE,
            "workers": workers,
        },
        "co_primaries": co_primaries,
        "exploratory_secondaries": secondaries,
        "hierarchical_gate": {
            "opened": gate_open,
            "supported_co_primaries": supported,
            "rule": HIERARCHY_RULE,
        },
        "retention": retention,
        "retention_selftest_forced": forced,
        "gates": {
            "n_confirm_ge_min": n_confirm >= min_confirm_n,
            "all_preregistered_seeds_present": all(
                len(results[s]) == len(event_seeds) for s in subjects
            ),
            "shared_fold_assertions_passed": True,
            "freeze_record_verified": freeze is not None,
            "data_manifest_verified": True,
            "hierarchical_gate_opened": gate_open,
            "confirm_wording_allowed": confirm_wording,
            "claim_scope": (
                "external_confirmation_supported"
                if confirm_wording
                else "no_confirm_wording_permitted"
            ),
        },
        "per_subject": per_subject,
        "subject_log": {f"sub-{s:03d}": entry for s, entry in subject_log.items()},
        "seed_records": [
            {
                "event_seed": seed,
                "subjects": [
                    {"subject": f"sub-{s:03d}", **results[s][seed]} for s in subjects
                ],
            }
            for seed in event_seeds
        ],
        "provenance": {
            "code_sha256": {
                name: R0011._sha256(Path(__file__).resolve().parents[1] / name)
                for name in sorted(CODE_DEPENDENCIES)
            },
            "script_sha256": script_hashes(),
            "freeze_record": freeze,
            "data_manifest": manifest,
            "plan_amend_sha256_at_run": None,
        },
        "wall_clock_s": round(time.time() - started, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------
# 合成数据（只用于自测；结构与 ERP CORE P3 一致：33 导 1024 Hz、事件码 11–55 / 201 / 202）
# ---------------------------------------------------------------------------
BLINK_TOPOGRAPHY = {
    "FP1": 120.0,
    "FP2": 120.0,
    "F7": 45.0,
    "F8": 45.0,
    "F3": 60.0,
    "F4": 60.0,
    "Fz": 65.0,
    "FC3": 30.0,
    "FC4": 30.0,
    "FCz": 35.0,
    "C3": 12.0,
    "C4": 12.0,
    "C5": 10.0,
    "C6": 10.0,
    "Cz": 14.0,
    "CPz": 8.0,
    "P3": 5.0,
    "P4": 5.0,
    "Pz": 6.0,
    "P7": 4.0,
    "P8": 4.0,
    "P9": 3.0,
    "P10": 3.0,
    "PO3": 3.0,
    "PO4": 3.0,
    "PO7": 3.0,
    "PO8": 3.0,
    "O1": 2.0,
    "O2": 2.0,
    "Oz": 2.0,
}
P3_TOPOGRAPHY = {
    "Pz": 1.0,
    "CPz": 0.8,
    "P3": 0.6,
    "P4": 0.6,
    "Cz": 0.5,
    "PO3": 0.4,
    "PO4": 0.4,
    "Fz": 0.2,
}


def make_synthetic_p3_dataset(
    root: Path,
    n_trials_by_subject: dict[int, int],
    *,
    seed: int,
    events_tsv_for: set[int],
) -> None:
    """写出 BrainVision（+ 部分被试附 BIDS 式 events.tsv）的合成 ERP CORE P3 布局。"""
    import mne
    from mne.export import export_raw
    from scipy.signal import lfilter

    fs = RAW_SFREQ_HZ
    soa, pad = 1.5, 2.0
    channel_names = list(SCALP_30 + EOG_RAW_CHANNELS)
    for subject, n_trials in sorted(n_trials_by_subject.items()):
        rng = np.random.default_rng(
            derive_session_seed(seed, f"synthetic-sub-{subject:03d}")
        )
        n_samples = int((2 * pad + n_trials * soa) * fs)
        t = np.arange(n_samples) / fs
        sources = np.stack(
            [
                lfilter([1.0], [1.0, -0.98], rng.standard_normal(n_samples))
                for _ in range(6)
            ]
        )
        sources /= sources.std(axis=1, keepdims=True)
        scalp = rng.standard_normal(
            (len(SCALP_30), 6)
        ) * 3.0 @ sources + 1.5 * rng.standard_normal((len(SCALP_30), n_samples))
        alpha = 3.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))
        for name, gain in (
            ("O1", 1.0),
            ("O2", 1.0),
            ("Oz", 1.0),
            ("PO3", 0.7),
            ("PO4", 0.7),
            ("Pz", 0.4),
        ):
            scalp[SCALP_30.index(name)] += gain * alpha
        onsets, descriptions = [], []
        window = np.zeros(n_samples)
        for trial in range(n_trials):
            target_letter = trial * 5 // n_trials + 1
            letter = int(rng.integers(1, 6))
            code_time = pad + trial * soa + float(rng.uniform(-0.1, 0.1))
            onset = code_time + STIMULUS_EVENT_SHIFT_S
            onsets.append(code_time)
            descriptions.append(str(10 * target_letter + letter))
            if letter == target_letter:
                mask = (t >= onset + MEASURE_S[0]) & (t < onset + MEASURE_S[1])
                window[:] = 0.0
                window[mask] = np.hanning(int(mask.sum()))
                for name, gain in P3_TOPOGRAPHY.items():
                    scalp[SCALP_30.index(name)] += 12.0 * gain * window
            onsets.append(onset + float(rng.uniform(0.35, 0.65)))
            descriptions.append(
                str(RESPONSE_CORRECT if rng.uniform() < 0.95 else RESPONSE_INCORRECT)
            )
        blink = np.zeros(n_samples)
        for centre in np.cumsum(
            rng.exponential(1 / 0.3, size=int(0.6 * n_samples / fs))
        ):
            if centre >= n_samples / fs:
                break
            blink += np.exp(-0.5 * ((t - centre) / 0.064) ** 2)
        saccade = np.zeros(n_samples)
        for centre in np.cumsum(
            rng.exponential(1 / 0.2, size=int(0.4 * n_samples / fs))
        ):
            if centre >= n_samples / fs:
                break
            saccade += float(rng.choice([-1.0, 1.0])) * np.exp(
                -0.5 * ((t - centre) / 0.05) ** 2
            )
        for name, gain in BLINK_TOPOGRAPHY.items():
            scalp[SCALP_30.index(name)] += gain * blink
        scalp[SCALP_30.index("F7")] += 12.0 * saccade
        scalp[SCALP_30.index("F8")] -= 12.0 * saccade
        scalp[SCALP_30.index("FP1")] += 5.0 * saccade
        scalp[SCALP_30.index("FP2")] -= 5.0 * saccade
        noise = lambda: 2.0 * rng.standard_normal(n_samples)  # noqa: E731
        heog_left = (
            0.3 * scalp[SCALP_30.index("FP1")] + 25.0 * blink + 40.0 * saccade + noise()
        )
        heog_right = (
            0.3 * scalp[SCALP_30.index("FP2")] + 25.0 * blink - 40.0 * saccade + noise()
        )
        veog_lower = 0.2 * scalp[SCALP_30.index("FP2")] - 100.0 * blink + noise()
        data = np.vstack((scalp, heog_left, heog_right, veog_lower)) * 1e-6
        info = mne.create_info(channel_names, fs, "eeg")
        raw = mne.io.RawArray(data, info, verbose="ERROR")
        raw.set_annotations(
            mne.Annotations(onsets, np.zeros(len(onsets)), descriptions)
        )
        tag = f"sub-{subject:03d}"
        out_dir = root / tag / "eeg"
        out_dir.mkdir(parents=True, exist_ok=True)
        export_raw(
            out_dir / f"{tag}_task-{TASK_NAME}_eeg.vhdr",
            raw,
            fmt="brainvision",
            overwrite=True,
            verbose="ERROR",
        )
        if subject in events_tsv_for:
            lines = ["onset\tduration\ttrial_type\tvalue"]
            for onset, description in zip(onsets, descriptions, strict=True):
                kind = (
                    "response"
                    if int(description) >= 200
                    else (
                        "stimulus/target"
                        if int(description) in TARGET_CODES
                        else "stimulus/non-target"
                    )
                )
                lines.append(f"{onset:.6f}\t0.0\t{kind}\t{description}")
            (out_dir / f"{tag}_task-{TASK_NAME}_events.tsv").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )


def selftest(out_dir: Path, workers: int) -> dict:
    """秒级合成自测：跑通全链并断言若干机械不变量；产物 status 钉成非科学。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = out_dir / "synthetic_data"
    trials = {s: SELFTEST_IO_TRIALS for s in IO_ONLY_SUBJECTS}
    trials.update({s: SELFTEST_CONFIRM_TRIALS for s in SELFTEST_CONFIRM_SUBJECTS})
    make_synthetic_p3_dataset(
        data_root,
        trials,
        seed=EVENT_SEEDS[0],
        events_tsv_for={s for s in trials if s % 2 == 0},
    )
    manifest_path = out_dir / "data_manifest.json"
    write_data_manifest(
        data_root,
        tuple(trials),
        manifest_path,
        source="synthetic (selftest)",
        version="n/a",
        license_text="n/a",
        download_date="n/a",
    )
    exclusions_path = out_dir / "official_exclusions.json"
    exclusions_path.write_text(
        json.dumps(
            {
                "paradigm": TASK_NAME,
                "source_file": "synthetic",
                "source_sha256": None,
                "excluded_subjects": [SELFTEST_CONFIRM_SUBJECTS[-1]],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    analysed = [
        s for s in SELFTEST_CONFIRM_SUBJECTS if s != SELFTEST_CONFIRM_SUBJECTS[-1]
    ]
    payload = run_confirm(
        data_root,
        out_dir / "metrics.json",
        manifest_path=manifest_path,
        exclusions_path=exclusions_path,
        workers=workers,
        freeze_record=None,
        event_seeds=SELFTEST_SEEDS,
        n_permutations=SELFTEST_PERMUTATIONS,
        confirm_subjects=tuple(SELFTEST_CONFIRM_SUBJECTS),
        min_confirm_n=len(analysed),
        selftest=True,
    )
    checks = {}
    checks["schema_keys_match_r0011_family"] = {
        "design",
        "gates",
        "per_subject",
        "seed_records",
        "provenance",
        "plan_hash",
        "schema_version",
        "status",
    } <= set(payload)
    checks["status_is_selftest"] = payload["status"] == STATUS_SELFTEST
    checks["excluded_subject_absent"] = (
        f"sub-{SELFTEST_CONFIRM_SUBJECTS[-1]:03d}"
        not in payload["design"]["confirm_subjects_analysed"]
    )
    checks["k_is_4_for_30_channels"] = (
        payload["design"]["selected_k"] == 4 == k_from_channel_count(30)
    )
    raw_p3 = (
        payload["retention"]["raw_p3_mean_amplitude_uv"]["mean"]
        if payload["retention"].get("by_arm")
        else payload["retention_selftest_forced"]["raw_p3_mean_amplitude_uv"]["mean"]
    )
    checks["raw_p3_mean_amplitude_in_4_8_uv"] = (
        4.0 <= raw_p3 <= 8.0
    )  # 合成注入 12 µV × hann ⇒ 均幅 6 µV：单位与窗口对齐哨兵
    checks["signflip_zero_vector_p_is_1"] = (
        signflip_test(np.zeros(7), seed=1)["p_two_sided"] == 1.0
    )
    checks["signflip_exact_n5_all_positive_p_is_2_over_32"] = (
        abs(signflip_test(np.ones(5), seed=1)["p_two_sided"] - 2 / 32) < 1e-12
    )
    mc = signflip_test(np.arange(1, 26, dtype=float) - 5.0, seed=SIGNFLIP_SEED)
    checks["signflip_monte_carlo_for_n_gt_20"] = (
        mc["method"] == "monte_carlo" and mc["n_resamples"] == SIGNFLIP_MONTE_CARLO
    )
    exp003b = importlib.util.spec_from_file_location(
        "exp003b", Path(__file__).resolve().with_name("run_surrogate_energy_removal.py")
    )
    module = importlib.util.module_from_spec(exp003b)
    exp003b.loader.exec_module(module)
    probe = {"a": 0.03, "b": 0.01, "c": 0.2}
    checks["holm_matches_exp003b"] = holm(probe, 0.05) == module._holm(probe, 0.05)
    checks["verdict_exits"] = (
        verdict([-0.05, -0.02], "negative", True) == "支持"
        and verdict([-0.005, 0.004], None, False) == "否定"
        and verdict([0.01, 0.05], "negative", True) == "否定"
        and verdict([-0.02, 0.03], None, False) == "无结论"
        and verdict([0.02, 0.05], None, True) == "支持"
    )
    first = payload["seed_records"][0]["subjects"][0]
    frontal = [SCALP_30.index(name) for name in ("FP1", "FP2")]
    sub_id = int(first["subject"].split("-")[1])
    sigma = seed_arms_for_check = None
    record = load_erpcore_p3_subject(data_root, sub_id)
    data = prepare_subject(record)
    sigma = seed_event_arms(data, SELFTEST_SEEDS[0])["sigma_ocular"]["independent_eog"]
    pieces = {
        s: seed_independent_pieces(
            prepare_subject(load_erpcore_p3_subject(data_root, s))
        )
        for s in analysed
    }
    seed_arms_for_check = {
        s: {
            SELFTEST_SEEDS[0]: seed_event_arms(
                prepare_subject(load_erpcore_p3_subject(data_root, s)),
                SELFTEST_SEEDS[0],
            )
        }
        for s in analysed
    }
    models, _, _ = fit_loso_models(
        SELFTEST_SEEDS[0], sub_id, analysed, pieces, seed_arms_for_check, 4
    )
    model = models["independent_eog"]
    keep = np.setdiff1d(np.arange(model.filters_.shape[1]), model.ocular_idx_)
    matrix = model.patterns_[:, keep] @ model.filters_[:, keep].T
    ratio = float(
        np.trace((matrix @ sigma @ matrix.T)[np.ix_(frontal, frontal)])
        / np.trace(sigma[np.ix_(frontal, frontal)])
    )
    checks["independent_eog_removes_synthetic_frontal_blink_energy"] = ratio < 0.9
    checks["loso_filters_differ_between_subjects"] = (
        payload["seed_records"][0]["subjects"][0]["filter_sha256"]["independent_eog"]
        != payload["seed_records"][0]["subjects"][1]["filter_sha256"]["independent_eog"]
    )
    report = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "frontal_energy_ratio_independent_eog": ratio,
        "raw_p3_mean_amplitude_uv": raw_p3,
        "co_primary_verdicts": {
            name: payload["co_primaries"][name]["verdict"]
            for name in payload["co_primaries"]
        },
        "wall_clock_s": payload["wall_clock_s"],
    }
    (out_dir / "selftest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-root", type=Path, help="ERP CORE P3 root (raw EEGLAB or BIDS layout)"
    )
    parser.add_argument(
        "--data-manifest",
        type=Path,
        help="Checksum manifest for the input dataset",
    )
    parser.add_argument(
        "--official-exclusions",
        type=Path,
        help="Official P3 exclusion list (JSON)",
    )
    parser.add_argument("--out", type=Path, help="Path to write metrics.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--freeze-record",
        type=Path,
        default=Path(__file__).resolve().parents[1] / FREEZE_RECORD_RELPATH,
    )
    parser.add_argument(
        "--selftest", type=Path, help="Output directory for the synthetic check"
    )
    args = parser.parse_args()
    if args.selftest is not None:
        report = selftest(args.selftest, args.workers)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report["all_pass"] else 1
    missing = [
        name
        for name in ("data_root", "data_manifest", "official_exclusions", "out")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"missing required arguments for the frozen run: {missing}")
    payload = run_confirm(
        args.data_root,
        args.out,
        manifest_path=args.data_manifest,
        exclusions_path=args.official_exclusions,
        workers=args.workers,
        freeze_record=args.freeze_record,
    )
    for name in payload["co_primaries"]:
        entry = payload["co_primaries"][name]
        print(
            f"{name} {entry['contrast']}: mean {entry['mean']:+.6f} CI {entry['mean_ci95'][0]:+.6f},{entry['mean_ci95'][1]:+.6f} "
            f"p_signflip {entry['signflip']['p_two_sided']:.5f} p_holm {entry['holm']['p_holm']:.5f} => {entry['verdict']}"
        )
    print(json.dumps(payload["gates"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
