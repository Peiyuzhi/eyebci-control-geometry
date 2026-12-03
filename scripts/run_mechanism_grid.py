#!/usr/bin/env python3
"""Run the known-truth simulation grid."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.thresholds import value
from src.data.mechanism_sim import (  # noqa: E402
    EPOCH_SECONDS,
    FS,
    GUARD_S,
    HALF_WINDOW_S,
    N_CHANNELS,
    N_EPOCHS,
    _coverage_mask,
    simulate,
)
from src.data.ocular_null import sample_ocular_free_events  # noqa: E402
from src.eval.calibrated_probe import empirical_null_probe  # noqa: E402
from src.method.matched_projection import fit_matched_projections  # noqa: E402
from src.method.random_projection import fixed_rank_random_projection  # noqa: E402
from src.utils.covariance import class_conditional_cov, cov_from_segments  # noqa: E402

PLAN_HASH = "0ae93901d55d66c0872ea9cf7bdd84e8993b42857bebeb004e0043f1680bafa7"
EVENT_SEEDS = tuple(range(value("event_seed_first"), value("event_seed_last") + 1))
OCCUPANCIES = tuple(value("simulation_occupancy"))
SD_RATIOS = tuple(value("simulation_sd_ratios"))
ASSOCIATIONS = tuple(value("simulation_association"))


SELECTED_K = max(value("k_minimum"), int(round(value("k_numerator") * N_CHANNELS / value("k_denominator"))))
OVERAGGRESSIVE_K = value("simulation_oracle_high_rank")

METHODS = (
    "raw",
    "oracle_gevd_k4",
    "eog_regression",
    "uniform_gevd_k4",
    "guarded_gevd_k4",
    "random_rank4",
    "overaggressive_k12",
)
JUDGED_METHODS = (
    "oracle_gevd_k4",
    "eog_regression",
    "uniform_gevd_k4",
    "guarded_gevd_k4",
    "overaggressive_k12",
)
DECISION_BASELINE = "random_rank4"
EVALUATORS = ("oracle", "uniform", "guarded", "circular")
CODE_DEPENDENCIES = (
    "scripts/run_mechanism_grid.py",
    "src/data/mechanism_sim.py",
    "src/data/ocular_null.py",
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


def _flatten(epochs: np.ndarray) -> np.ndarray:
    """(n_epochs, n_ch, n_times) -> (n_ch, n_epochs*n_times)。"""
    return np.transpose(epochs, (1, 0, 2)).reshape(epochs.shape[1], -1)


def _apply_matrix(matrix: np.ndarray, epochs: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njt->nit", matrix, epochs)


def _global_time() -> np.ndarray:
    n_times = int(round(EPOCH_SECONDS * FS))
    within = np.arange(n_times) / FS
    return (np.arange(N_EPOCHS)[:, None] * EPOCH_SECONDS + within[None, :]).reshape(-1)


def _labels_from_events(event_times: np.ndarray) -> np.ndarray:
    labels = np.zeros(N_EPOCHS, dtype=np.int64)
    index = np.floor(np.asarray(event_times) / EPOCH_SECONDS).astype(int)
    labels[np.clip(index, 0, N_EPOCHS - 1)] = 1
    return labels


def _uniform_events(
    task_windows: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """任务窗内按长度加权均匀采样 count 个中心（与污染臂唯一差别是支撑集）。"""
    lower = task_windows[:, 0] + HALF_WINDOW_S
    upper = task_windows[:, 1] - HALF_WINDOW_S
    lengths = upper - lower
    index = rng.choice(len(lengths), size=count, p=lengths / lengths.sum())
    return np.sort(rng.uniform(lower[index], upper[index]))


def _circular_events(
    event_times: np.ndarray,
    session_span: float,
    n_sessions: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """事件序列在 session 内循环移位，保 ISI 结构与每 session 事件数。"""
    shifted = []
    for session in range(n_sessions):
        start = session * session_span
        stop = start + session_span
        inside = event_times[(event_times >= start) & (event_times < stop)]
        if len(inside) == 0:
            continue
        offset = rng.uniform(0.0, session_span)
        moved = start + np.mod(inside - start + offset, session_span)
        # 内缩，保证 ±0.2 s 覆盖窗不越 session 边界
        moved = np.clip(moved, start + HALF_WINDOW_S, stop - HALF_WINDOW_S)
        shifted.append(moved)
    return np.sort(np.concatenate(shifted)) if shifted else np.array([])


def _ocular_covariance(
    observed_flat: np.ndarray, events: np.ndarray, time_axis: np.ndarray
):
    mask = _coverage_mask(events, time_axis)
    if int(mask.sum()) < 32:
        return None
    covariance = cov_from_segments(observed_flat, mask)
    trace = float(np.trace(covariance))
    return covariance / trace if trace > 0 else None


def _projection_matrix(model) -> np.ndarray:
    keep = np.setdiff1d(np.arange(model.filters_.shape[1]), model.ocular_idx_)
    return model.patterns_[:, keep] @ model.filters_[:, keep].T


def _removed_pattern_basis(model) -> np.ndarray:
    return model.patterns_[:, model.ocular_idx_]


def _eog_regression_weights(observed: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """全局最小二乘系数 b（n_ch,），使 ||X - b eog|| 最小。"""
    x = _flatten(observed)
    e = eog.reshape(-1)
    denominator = float(e @ e)
    if denominator <= 0.0:
        raise ValueError("EOG channel has zero energy")
    return (x @ e) / denominator


def _run_cell(
    seed: int,
    occupancy: float,
    sd_ratio: float,
    association: float,
    n_permutations: int,
) -> dict:
    truth = simulate(
        seed=seed, occupancy=occupancy, sd_ratio=sd_ratio, association=association
    )
    time_axis = _global_time()
    observed_flat = _flatten(truth.observed)
    n_events = len(truth.event_times)
    surrogate_rng = np.random.default_rng(
        seed + 7_000_000 + int(round(occupancy * 100))
    )
    session_span = EPOCH_SECONDS * (N_EPOCHS // int(truth.session_ids.max() + 1))
    n_sessions = int(truth.session_ids.max() + 1)

    # ---- 代理事件构造（格内 count-matched 到真值事件数）----
    events = {"oracle": truth.event_times}
    excluded = []
    events["uniform"] = _uniform_events(truth.task_windows, n_events, surrogate_rng)
    try:
        events["guarded"] = sample_ocular_free_events(
            truth.task_windows,
            truth.event_times,
            n_events,
            surrogate_rng,
            half_window_s=HALF_WINDOW_S,
            guard_s=GUARD_S,
        )
    except ValueError as exc:
        excluded.append({"construction": "guarded", "reason": str(exc)})
        events["guarded"] = None
    events["circular"] = _circular_events(
        truth.event_times, session_span, n_sessions, surrogate_rng
    )

    # ---- 协方差与占比诊断 ----
    covariances, shares = {}, {}
    pattern = truth.ocular_pattern.reshape(-1, 1)
    for name, times in events.items():
        if times is None or len(times) < 2:
            covariances[name] = None
            shares[name] = None
            continue
        covariance = _ocular_covariance(observed_flat, times, time_axis)
        covariances[name] = covariance
        if covariance is None:
            shares[name] = None
        else:
            numerator = float(pattern.T @ covariance @ pattern)
            shares[name] = numerator / float(np.trace(covariance))

    # ---- 清洗方法 ----
    sigma_task = class_conditional_cov(truth.observed, truth.y_task)
    sigma_task = sigma_task / float(np.trace(sigma_task))
    usable = {n: c for n, c in covariances.items() if c is not None and n != "circular"}
    models_k = fit_matched_projections(usable, sigma_task, n_remove=SELECTED_K)
    models_over = fit_matched_projections(
        {"oracle": usable["oracle"]}, sigma_task, n_remove=OVERAGGRESSIVE_K
    )
    random_matrix = fixed_rank_random_projection(
        N_CHANNELS, SELECTED_K, seed=seed + 3_000_000
    )
    beta = _eog_regression_weights(truth.observed, truth.eog)

    operators = {
        "raw": np.eye(N_CHANNELS),
        "oracle_gevd_k4": _projection_matrix(models_k["oracle"]),
        "uniform_gevd_k4": _projection_matrix(models_k["uniform"]),
        "random_rank4": random_matrix,
        "overaggressive_k12": _projection_matrix(models_over["oracle"]),
    }
    if "guarded" in models_k:
        operators["guarded_gevd_k4"] = _projection_matrix(models_k["guarded"])

    # ---- 真值终点 ρ / δ（把算子作用到隔离的真值分量上）----
    from src.data.mechanism_sim import (
        EOG_BRAIN_LEAKAGE,
        EYE_CENTER,
        EYE_WIDTH,
        _gaussian_field,
    )
    from src.data.mechanism_sim import channel_layout

    frontal = _gaussian_field(channel_layout(), EYE_CENTER, EYE_WIDTH)
    eog_brain_part = EOG_BRAIN_LEAKAGE * np.einsum("c,ict->it", frontal, truth.brain)
    eog_ocular_part = truth.ocular_source

    ocular_energy = float(np.sum(truth.ocular**2))
    brain_energy = float(np.sum(truth.brain**2))

    def apply_method(name: str, signal: np.ndarray, eog_part: np.ndarray) -> np.ndarray:
        if name == "eog_regression":
            return signal - np.einsum("c,it->ict", beta, eog_part)
        return _apply_matrix(operators[name], signal)

    available = [m for m in METHODS if m == "eog_regression" or m in operators]
    truth_metrics = {}
    for method in available:
        residual = apply_method(method, truth.ocular, eog_ocular_part)
        distorted = apply_method(method, truth.brain, eog_brain_part) - truth.brain
        rho = float(np.sum(residual**2) / ocular_energy)
        delta = float(np.sum(distorted**2) / brain_energy)
        truth_metrics[method] = {
            "rho_residual_ocular": rho,
            "delta_brain_distortion": delta,
            "U_equal": rho + delta,
            "U_w75_25": 0.75 * rho + 0.25 * delta,
            "U_w25_75": 0.25 * rho + 0.75 * delta,
        }

    # ---- 清洗后的观测（探针输入）----
    cleaned = {m: apply_method(m, truth.observed, truth.eog) for m in available}

    # ---- 逐 evaluator 的探针 ----
    estimates: dict[str, dict[str, float]] = {}
    for evaluator_index, evaluator in enumerate(EVALUATORS):
        times = events[evaluator]
        if times is None or len(times) < 2:
            estimates[evaluator] = None
            continue
        labels = truth.y_ocular if evaluator == "oracle" else _labels_from_events(times)
        if len(np.unique(labels)) != 2:
            excluded.append(
                {"construction": evaluator, "reason": "degenerate probe labels"}
            )
            estimates[evaluator] = None
            continue
        per_method = {}
        degenerate = False
        for method_index, method in enumerate(available):
            try:
                result = empirical_null_probe(
                    cleaned[method],
                    labels,
                    truth.groups,
                    truth.session_ids,
                    n_splits=n_sessions,
                    n_permutations=n_permutations,
                    seed=seed + evaluator_index * 1000 + method_index,
                    fold_seed=seed,
                )
            except ValueError as exc:
                excluded.append({"construction": evaluator, "reason": str(exc)})
                degenerate = True
                break
            per_method[method] = float(result["auroc_excess"])
        estimates[evaluator] = None if degenerate else per_method

    # ---- 子空间诊断：去除子空间与真值眼动方向的主角 ----
    angles = {}
    for name, model in models_k.items():
        basis = _removed_pattern_basis(model)
        angles[name] = float(np.degrees(subspace_angles(basis, pattern)[0]))
    angles["overaggressive_k12"] = float(
        np.degrees(
            subspace_angles(_removed_pattern_basis(models_over["oracle"]), pattern)[0]
        )
    )
    angles["random_rank4"] = float(
        np.degrees(
            subspace_angles(
                np.linalg.qr(np.eye(N_CHANNELS) - random_matrix)[0][:, :SELECTED_K],
                pattern,
            )[0]
        )
    )

    return {
        "seed": int(seed),
        "occupancy": float(occupancy),
        "sd_ratio": float(sd_ratio),
        "association": float(association),
        "load": float(occupancy * sd_ratio**2),
        "n_events": int(n_events),
        "realized_duty_cycle": truth.realized_duty_cycle,
        "positive_epoch_rate": truth.factors["positive_epoch_rate"],
        "methods_available": available,
        "truth": truth_metrics,
        "estimates": estimates,
        "ocular_covariance_share": shares,
        "principal_angle_deg": angles,
        "excluded": excluded,
    }


def _discordant_fraction(
    order_a: dict[str, float], order_b: dict[str, float], methods: list[str]
) -> float:
    """两个打分给出的排序之间的不一致方法对占比（并列不计不一致）。"""
    pairs = list(itertools.combinations(methods, 2))
    if not pairs:
        return float("nan")
    discordant = 0
    for left, right in pairs:
        sign_a = np.sign(order_a[left] - order_a[right])
        sign_b = np.sign(order_b[left] - order_b[right])
        if sign_a != 0 and sign_b != 0 and sign_a != sign_b:
            discordant += 1
    return discordant / len(pairs)


def _aggregate(cells: list[dict]) -> dict:
    """Aggregate misranking, false benefits and the two prespecified simulation criteria."""
    per_cell = []
    for cell in cells:
        methods = cell["methods_available"]
        estimates = cell["estimates"]
        truth = cell["truth"]
        record = {
            key: cell[key]
            for key in ("seed", "occupancy", "sd_ratio", "association", "load")
        }
        oracle_scores = estimates.get("oracle")
        m1, m2, false_benefit, miss = {}, {}, {}, {}
        for evaluator in EVALUATORS:
            scores = estimates.get(evaluator)
            if scores is None:
                m1[evaluator] = m2[evaluator] = None
                false_benefit[evaluator] = miss[evaluator] = None
                continue
            shared = [m for m in methods if m in scores]
            m1[evaluator] = (
                _discordant_fraction(scores, oracle_scores, shared)
                if oracle_scores is not None
                else None
            )
            m2[evaluator] = _discordant_fraction(
                scores, {m: truth[m]["U_equal"] for m in shared}, shared
            )
            judged = [m for m in JUDGED_METHODS if m in scores]
            baseline_estimate = scores[DECISION_BASELINE]
            baseline_truth = truth[DECISION_BASELINE]["rho_residual_ocular"]
            fp = fp_total = fn = fn_total = 0
            for method in judged:
                decided = scores[method] < baseline_estimate
                actual = truth[method]["rho_residual_ocular"] < baseline_truth
                if actual:
                    fn_total += 1
                    fn += int(not decided)
                else:
                    fp_total += 1
                    fp += int(decided)
            false_benefit[evaluator] = fp / fp_total if fp_total else None
            miss[evaluator] = fn / fn_total if fn_total else None
        record.update(
            {
                "M1": m1,
                "M2": m2,
                "false_benefit": false_benefit,
                "miss": miss,
                "share_uniform": cell["ocular_covariance_share"].get("uniform"),
                "share_guarded": cell["ocular_covariance_share"].get("guarded"),
                "share_oracle": cell["ocular_covariance_share"].get("oracle"),
            }
        )
        per_cell.append(record)

    def _cell_median(occupancy, sd_ratio, extractor):
        values = [
            extractor(r)
            for r in per_cell
            if r["occupancy"] == occupancy
            and r["sd_ratio"] == sd_ratio
            and extractor(r) is not None
            and np.isfinite(extractor(r))
        ]
        return float(np.median(values)) if values else None

    grid, loads = [], []
    for occupancy, sd_ratio in itertools.product(OCCUPANCIES, SD_RATIOS):
        share = _cell_median(occupancy, sd_ratio, lambda r: r["share_uniform"])
        gap = _cell_median(
            occupancy,
            sd_ratio,
            lambda r: (
                None
                if r["M1"]["uniform"] is None or r["M1"]["guarded"] is None
                else r["M1"]["uniform"] - r["M1"]["guarded"]
            ),
        )
        grid.append(
            {
                "occupancy": occupancy,
                "sd_ratio": sd_ratio,
                "load": occupancy * sd_ratio**2,
                "median_share_uniform": share,
                "median_M1_uniform_minus_guarded": gap,
                "median_M1_uniform": _cell_median(
                    occupancy, sd_ratio, lambda r: r["M1"]["uniform"]
                ),
                "median_M1_guarded": _cell_median(
                    occupancy, sd_ratio, lambda r: r["M1"]["guarded"]
                ),
                "median_M1_circular": _cell_median(
                    occupancy, sd_ratio, lambda r: r["M1"]["circular"]
                ),
            }
        )
        loads.append(occupancy * sd_ratio**2)

    def _spearman(key):
        pairs = [(g["load"], g[key]) for g in grid if g[key] is not None]
        if len(pairs) < 3:
            return {"rho": None, "p": None, "n": len(pairs)}
        x, y = zip(*pairs)
        result = spearmanr(x, y)
        return {
            "rho": float(result.statistic),
            "p": float(result.pvalue),
            "n": len(pairs),
        }

    share_trend = _spearman("median_share_uniform")
    gap_trend = _spearman("median_M1_uniform_minus_guarded")

    def _overall(extractor):
        values = [
            extractor(r)
            for r in per_cell
            if extractor(r) is not None and np.isfinite(extractor(r))
        ]
        return float(np.mean(values)) if values else None

    overall = {
        evaluator: {
            "M1_mean": _overall(lambda r, e=evaluator: r["M1"][e]),
            "M2_mean": _overall(lambda r, e=evaluator: r["M2"][e]),
            "false_benefit_mean": _overall(
                lambda r, e=evaluator: r["false_benefit"][e]
            ),
            "miss_mean": _overall(lambda r, e=evaluator: r["miss"][e]),
        }
        for evaluator in EVALUATORS
    }

    mechanism_pass = bool(
        share_trend["rho"] is not None
        and share_trend["rho"] >= value("simulation_mechanism_rho")
        and share_trend["p"] is not None
        and share_trend["p"] < value("simulation_mechanism_alpha")
        and gap_trend["rho"] is not None
        and gap_trend["rho"] >= value("simulation_mechanism_rho")
        and gap_trend["p"] is not None
        and gap_trend["p"] < value("simulation_mechanism_alpha")
    )
    guarded, uniform = overall["guarded"], overall["uniform"]
    utility_checks = {
        "M1_guarded_le_uniform_minus_0.05": (
            None
            if guarded["M1_mean"] is None or uniform["M1_mean"] is None
            else bool(guarded["M1_mean"] <= uniform["M1_mean"] - value("simulation_utility_delta"))
        ),
        "false_benefit_guarded_le_uniform_minus_0.05": (
            None
            if guarded["false_benefit_mean"] is None
            or uniform["false_benefit_mean"] is None
            else bool(
                guarded["false_benefit_mean"] <= uniform["false_benefit_mean"] - value("simulation_utility_delta")
            )
        ),
        "miss_guarded_le_uniform_plus_0.05": (
            None
            if guarded["miss_mean"] is None or uniform["miss_mean"] is None
            else bool(guarded["miss_mean"] <= uniform["miss_mean"] + value("simulation_utility_delta"))
        ),
    }
    utility_pass = all(value is True for value in utility_checks.values())

    return {
        "per_cell": per_cell,
        "grid_by_load": sorted(grid, key=lambda g: g["load"]),
        "mechanism_gate": {
            "share_uniform_vs_load": share_trend,
            "M1_gap_vs_load": gap_trend,
            "passed": mechanism_pass,
            "consequence_if_failed": (
                "delete covariance-dominance causal explanation; keep empirical bounds only"
            ),
        },
        "utility_gate": {
            "checks": utility_checks,
            "passed": utility_pass,
            "consequence_if_failed": "delete 'validated protocol' wording",
        },
        "overall_by_evaluator": overall,
    }


def run(out_path: Path, n_permutations: int, workers: int, seeds: tuple) -> dict:
    started = time.time()
    project_root = Path(__file__).resolve().parents[1]
    jobs = [
        (seed, occupancy, sd_ratio, association)
        for seed in seeds
        for occupancy, sd_ratio, association in itertools.product(
            OCCUPANCIES, SD_RATIOS, ASSOCIATIONS
        )
    ]
    cells = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_cell, *job, n_permutations) for job in jobs]
        for index, future in enumerate(futures, 1):
            cells.append(future.result())
            if index % 18 == 0:
                print(f"{index}/{len(jobs)} cells complete", flush=True)

    aggregate = _aggregate(cells)
    payload = {
        "schema_version": "eyebci-mechanism-grid-v1",
        "status": "SYNTHETIC_GROUND_TRUTH_MECHANISM_GRID",
        "plan_hash": PLAN_HASH,
        "plan_amend_sha256": None,
        "design": {
            "occupancies": list(OCCUPANCIES),
            "sd_ratios": list(SD_RATIOS),
            "associations": list(ASSOCIATIONS),
            "n_cells": len(OCCUPANCIES) * len(SD_RATIOS) * len(ASSOCIATIONS),
            "seeds": list(seeds),
            "methods": list(METHODS),
            "evaluators": list(EVALUATORS),
            "selected_k": SELECTED_K,
            "overaggressive_k": OVERAGGRESSIVE_K,
            "k_rule": "max(1, round(6*C/46)) with C=32",
            "n_permutations": n_permutations,
            "decision_baseline": DECISION_BASELINE,
            "workers": workers,
        },
        "results": aggregate,
        "cells": cells,
        "runtime_seconds": round(time.time() - started, 1),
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
    parser.add_argument("--null-permutations", type=int, default=value("simulation_null_permutations"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--n-seeds", type=int, default=len(EVENT_SEEDS))
    args = parser.parse_args()
    result = run(
        args.out, args.null_permutations, args.workers, EVENT_SEEDS[: args.n_seeds]
    )
    print(
        json.dumps(
            {
                "mechanism_gate": result["results"]["mechanism_gate"]["passed"],
                "utility_gate": result["results"]["utility_gate"]["passed"],
                "runtime_seconds": result["runtime_seconds"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
