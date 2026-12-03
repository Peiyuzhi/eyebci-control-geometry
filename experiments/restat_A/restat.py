#!/usr/bin/env python
"""Run the post-submission sensitivity analyses on archived results."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path
import json
import re

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "geometry": ROOT / "experiments/EXP001-geometry/runs/r0003/metrics.json",
    "erp": ROOT / "figure_data/erp.json",
    "ica": ROOT / "experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json",
    "simulation": ROOT / "figure_data/simulation.json",
    "eye_full": ROOT / "figure_data/eye_full.json",
    "eye_prior": ROOT / "figure_data/eye_matched.json",
    "numbers": ROOT / "numbers.tex",
    "new_evidence": ROOT / "generated/new_evidence.tex",
}
SEED = 2026090299
RESAMPLES = 20_000
ALPHA = 0.05
DELTAS = (0.005, 0.01, 0.02)
MARGINS = (0.3, 0.5, 0.63, 0.8, 1.0)
SUBJECTS = "S16 S18 S20 S21 S22 S23 S25 S28 S29 S30 S31".split()
GEOMETRY = {
    "random_R_minus_random_rank6": ("白化−欧氏", "RRvsR"),
    "random_rank6_minus_uniform": ("欧氏−uniform", "RvsU"),
    "random_R_minus_uniform": ("白化−uniform", "RRvsU"),
}
ERP_ARMS = {
    "eog_regression": ("LS-EOG", "Eogreg"),
    "independent_eog": ("监督 EOG", "Sup"),
    "uniform": ("Uniform", "Uni"),
    "guarded": ("Guarded", "Gua"),
    "circular": ("Circular", "Circ"),
    "random_rank": ("随机同秩", "Rank"),
}
ICA_ARMS = {
    "ica_iclabel_eye": ("ICA eye", "Eye"),
    "ica_iclabel_tutorial": ("ICA tutorial", "Tut"),
}
SIM_METHODS = {
    "raw": ("Raw", "Raw"),
    "eog_regression": ("LS-EOG", "Eogreg"),
    "uniform_gevd_k4": ("Uniform GEVD", "Unigevd"),
    "guarded_gevd_k4": ("Guarded GEVD", "Guagevd"),
    "random_rank4": ("随机同秩", "Randfour"),
    "oracle_gevd_k4": ("Oracle k=4", "Oracle"),
    "overaggressive_k12": ("Oracle k=12", "Overagg"),
}
SIM_METRICS = {
    "rho_residual_ocular": "Rho",
    "delta_brain_distortion": "Delta",
    "U_equal": "U",
}
WEIGHTS = {"U_equal": "ρ+δ", "U_w25_75": "0.25ρ+0.75δ", "U_w75_25": "0.75ρ+0.25δ"}
NUMBER = r"[+-]?\d+(?:\.\d+)?"


@cache
def load(key):
    return json.loads(INPUTS[key].read_text())


@cache
def macros(key):
    pattern = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$")
    return {
        match[1]: (match[2], line_number)
        for line_number, line in enumerate(INPUTS[key].read_text().splitlines(), 1)
        if (match := pattern.fullmatch(line))
    }


class Checks:
    """稿件宏只作对照。任何失配都保留计算值、参考值和差额。"""

    def __init__(self):
        self.records = []

    def macro(self, name, actual, *, key="numbers"):
        tex, line = macros(key)[name]
        clean = re.sub(r"\s|[{}$]|\\,", "", tex)
        matches = re.findall(NUMBER, clean)
        if isinstance(actual, str):
            expected, delta, ok = tex, None, tex == actual
        else:
            vector = actual if isinstance(actual, list) else [actual]
            if len(matches) != len(vector):
                raise ValueError(f"{name}: 无法解析稿内数值 {tex!r}")
            formatted = [f"{v:.{len(s.partition('.')[2])}f}" for v, s in zip(vector, matches, strict=True)]
            deltas = [v - float(s) for v, s in zip(vector, matches, strict=True)]
            expected = clean
            delta = deltas if isinstance(actual, list) else deltas[0]
            ok = vector[0] < float(matches[0]) if clean.startswith("<") else formatted == matches
        self.records.append({
            "macro": name, "file": f"<local>/{INPUTS[key].relative_to(ROOT).as_posix()}", "line": line,
            "expected": expected, "computed": actual, "computed_minus_displayed": delta, "passed": ok,
        })

    def exact(self, name, actual, expected):
        self.compare(name, actual, expected, atol=0)

    def compare(self, name, actual, expected, *, atol):
        delta = None
        if np.asarray(actual).dtype.kind in "fiu" and np.asarray(expected).dtype.kind in "fiu":
            diff = np.asarray(actual) - np.asarray(expected)
            delta = diff.tolist()
            passed = bool(np.all(np.abs(diff) <= atol))
        else:
            passed = actual == expected
        self.records.append({
            "reference": name, "expected": expected, "computed": actual,
            "computed_minus_reference": delta, "passed": passed,
        })

    def require(self):
        failed = [item for item in self.records if not item["passed"]]
        if failed:
            names = [item.get("macro") or item["reference"] for item in failed]
            raise ValueError("复现失配：" + "、".join(names))


def vector(values, size):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"需要 {size} 个有限值，实际形状 {result.shape}")
    return result


def describe(values, *, geometry=False, full=False):
    # 原几何脚本抽下标，原 ERP / Eye-BCI 脚本从有序被试值中抽取。
    rng = np.random.default_rng(SEED)
    shape = (RESAMPLES, len(values))
    samples = values[rng.integers(0, len(values), shape)] if geometry else rng.choice(values, size=shape)
    out = {
        "n": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
        "ci95": np.percentile(samples.mean(axis=1), (2.5, 97.5)).tolist(),
        "n_positive": int(np.count_nonzero(values > 0)),
        "n_negative": int(np.count_nonzero(values < 0)),
        "n_zero": int(np.count_nonzero(values == 0)),
    }
    if full:
        out["median_ci95"] = np.percentile(np.median(samples, axis=1), (2.5, 97.5)).tolist()
        out["wilcoxon_greater_p"] = float(stats.wilcoxon(values, alternative="greater", zero_method="wilcox").pvalue)
    return out


def archive_summary(checks, label, result, saved, *, geometry=False):
    fields = {"mean": "mean", "median": "median", "n": "n"}
    if geometry:
        fields.update({"ci95": "ci95", "n_positive": "n_positive"})
        checks.exact(f"{label}.n_negative", result["n_negative"], saved["n"] - saved["n_positive"])
    else:
        fields.update({"ci95": "mean_ci95", "median_ci95": "median_ci95",
                       "wilcoxon_greater_p": "wilcoxon_greater_p", "n_zero": "n_zero"})
        checks.exact(f"{label}.bootstrap_seed", SEED, saved["bootstrap_seed"])
        checks.exact(f"{label}.bootstrap_resamples", RESAMPLES, saved["bootstrap_resamples"])
    for computed, recorded in fields.items():
        checks.exact(f"{label}.{recorded}", result[computed], saved[recorded])


def geometry_baseline(checks, endpoint, keys):
    saved = load("geometry")
    checks.exact("geometry subjects", [s["subject"] for s in saved["subjects"]], SUBJECTS)
    checks.exact("geometry seeds", len(saved["operator_diagnostics"]), 20)
    checks.macro("Nsubjects", len(saved["subjects"]))
    checks.macro("GeoNseeds", len(saved["operator_diagnostics"]), key="new_evidence")
    values_by_key, summaries = {}, {}
    for contrast in keys:
        node = saved["comparisons"][endpoint]["contrasts"][contrast]
        values = vector(node["per_subject"], len(SUBJECTS))
        result = describe(values, geometry=True)
        archive_summary(checks, f"geometry.{endpoint}.{contrast}", result, node, geometry=True)
        _, tag = GEOMETRY[contrast]
        if endpoint == "aligned":
            prefix = "GeoEnergy" + tag
            for suffix, stat in {"Mean": "mean", "Ci": "ci95", "Median": "median", "Neg": "n_negative"}.items():
                checks.macro(prefix + suffix, result[stat], key="new_evidence")
            i = int(np.argmax(values))
            checks.macro(prefix + "Outlier", SUBJECTS[i], key="new_evidence")
            if tag == "RRvsR":
                checks.macro(prefix + "Pos", result["n_positive"], key="new_evidence")
            else:
                checks.macro(prefix + "OutlierValue", float(values[i]), key="new_evidence")
        elif tag == "RvsU":
            checks.macro("RANKvsUmean", result["mean"])
            checks.macro("RANKvsUci", result["ci95"])
        else:
            prefix = "GeoProbe" + tag
            for suffix, stat in {"Mean": "mean", "Ci": "ci95", "Neg": "n_negative"}.items():
                checks.macro(prefix + suffix, result[stat], key="new_evidence")
        values_by_key[contrast], summaries[contrast] = values, result
    return values_by_key, summaries


def geometry_analysis(checks, endpoint):
    keys = [key for key in GEOMETRY if endpoint != "aligned" or key != "random_rank6_minus_uniform"]
    data, summaries = geometry_baseline(checks, endpoint, keys)
    checks.require()
    s16 = SUBJECTS.index("S16")
    rows = {}
    for key, values in data.items():
        row = {
            "full": summaries[key],
            "without_S16": describe(np.delete(values, s16), geometry=True),
        }
        if endpoint == "aligned":
            loo = {subject: float(np.delete(values, i).mean()) for i, subject in enumerate(SUBJECTS)}
            row["leave_one_out_mean"] = loo
            row["leave_one_out_range"] = [min(loo.values()), max(loo.values())]
        rows[key] = row
    return {"subjects": SUBJECTS, "contrasts": rows}


def eye_direct(checks, name, key, prefix):
    node = load(key)["direct_effect"]
    if [s["subject"] for s in node["per_subject"]] != SUBJECTS:
        raise ValueError(f"{name}: 被试顺序与预期不一致")
    values = vector([s["mean_seed_guarded_minus_uniform"] for s in node["per_subject"]], len(SUBJECTS))
    summary = describe(values, full=True)
    archive_summary(checks, name, summary, node)
    checks.macro(prefix + "mean", summary["mean"])
    checks.macro(prefix + "ci", summary["ci95"])
    return summary


def equivalence_status(ci, delta, *, direction_ok=True, p_ok=True):
    lo, hi = ci
    if lo >= -delta and hi <= delta:
        return "等价"
    if (lo > 0 or hi < 0) and direction_ok and p_ok:
        return "确立"
    return "未定"


def equivalence_analysis(checks):
    geometry = geometry_baseline(checks, "auroc_excess", GEOMETRY)[1]
    intervals = {
        "GeoProbeRRvsRCi": (GEOMETRY["random_R_minus_random_rank6"][0], geometry["random_R_minus_random_rank6"]["ci95"]),
        "RANKvsUci": (GEOMETRY["random_rank6_minus_uniform"][0], geometry["random_rank6_minus_uniform"]["ci95"]),
        "GeoProbeRRvsUCi": (GEOMETRY["random_R_minus_uniform"][0], geometry["random_R_minus_uniform"]["ci95"]),
    }
    gu = eye_direct(checks, "full HEOG", "eye_full", "GU")
    prior = eye_direct(checks, "count matched", "eye_prior", "PriorGU")
    for suffix, stat in {"median": "median", "medianci": "median_ci95",
                         "wilcoxon": "wilcoxon_greater_p", "positive": "n_positive"}.items():
        checks.macro("GU" + suffix, gu[stat])
    checks.macro("GUciwidth", gu["ci95"][1] - gu["ci95"][0])
    intervals.update({
        "GUci": ("Guarded−uniform，全事件", gu["ci95"]),
        "GUmedianci": ("Guarded−uniform，中位数", gu["median_ci95"]),
        "PriorGUci": ("Guarded−uniform，旧标签", prior["ci95"]),
    })
    subs = load("eye_full")["direct_effect"]["per_subject"]

    def arm(name):
        return vector([s["mean_seed_auroc_excess_by_arm"][name] for s in subs], len(SUBJECTS))

    uniform, guarded, raw = arm("uniform"), arm("guarded"), arm("raw")
    supervised, random_rank = arm("independent_eog"), arm("random_rank6")
    circular, fp1 = arm("circular"), arm("fp1_derived")
    # 同一差值出现在多个宏时合并成一行，两个宏仍分别核对。
    extra = [
        ("MagComp", "幅度差 |欧氏−uniform|−|guarded−uniform|",
         np.abs(random_rank - uniform) - np.abs(guarded - uniform), ()),
        ("SUPvsU", "监督−uniform", supervised - uniform, ("SupUni",)),
        ("CIRCvsU", "Circular−uniform", circular - uniform, ()),
        ("RAWvsU", "Raw−uniform", raw - uniform, ()),
        ("FPONEvsU", "Fp1−uniform", fp1 - uniform, ()),
        ("SUPvsRaw", "监督−raw", supervised - raw, ("SupRaw",)),
        ("RANKvsRaw", "欧氏−raw", random_rank - raw, ()),
        ("UNIvsRaw", "Uniform−raw", uniform - raw, ()),
        ("GUAvsRaw", "Guarded−raw", guarded - raw, ()),
        ("SupGua", "监督−guarded", supervised - guarded, ()),
        ("SupCir", "监督−circular", supervised - circular, ()),
        ("SupFpd", "监督−Fp1", supervised - fp1, ()),
        ("RankGua", "欧氏−guarded", random_rank - guarded, ()),
    ]
    for prefix, label, values, aliases in extra:
        result = describe(values)
        macro_names = []
        for stem in (prefix, *aliases):
            mean, ci = (stem + "Mean", stem + "Ci") if stem in ("MagComp", "RankGua") else (stem + "mean", stem + "ci")
            checks.macro(mean, result["mean"])
            checks.macro(ci, result["ci95"])
            macro_names.append(ci)
        intervals[" / ".join(macro_names)] = (label, result["ci95"])
    erp_data = load("erp")
    erp = erp_data["co_primaries"]
    # 用已有未校正 p 重做 Holm。历史 100,000 次符号置换不重抽。
    raw_p = {key: node["signflip"]["p_two_sided"] for key, node in erp.items()}
    holm, running = {}, 0.0
    for i, key in enumerate(sorted(raw_p, key=raw_p.get)):
        running = max(running, min(1., (len(raw_p) - i) * raw_p[key]))
        holm[key] = running
    flags = {}
    for key, stem, label in [
        ("P1_construction", "ErpPOne", "ERP guarded−uniform"),
        ("P2_supervision", "ErpPTwo", "ERP 监督−uniform"),
    ]:
        node = erp[key]
        result = describe(vector(list(node["per_subject"].values()), 24), full=True)
        archive_summary(checks, f"ERP.{key}", result, node)
        checks.macro(stem + "Mean", result["mean"])
        checks.macro(stem + "Ci", result["ci95"])
        checks.exact(f"ERP.{key}.holm.p_holm", holm[key], node["holm"]["p_holm"])
        checks.macro(stem + "Holm", holm[key])
        ci = result["ci95"]
        p_ok = holm[key] < ALPHA
        direction_ok = stem == "ErpPOne" or ci[1] < 0
        verdict = equivalence_status(ci, 0.01, direction_ok=direction_ok, p_ok=p_ok)
        checks.macro(stem + "Verdict", {"确立": "supported", "未定": "inconclusive", "等价": "refuted"}[verdict])
        flags[stem + "Ci"] = {"direction_ok": direction_ok, "p_ok": p_ok}
        intervals[stem + "Ci"] = (label, ci)
    s3 = erp_data["exploratory_secondaries"]["S3_random_rank_minus_uniform"]
    erp_arms = [s["mean_seed_auroc_excess_by_arm"] for s in erp_data["per_subject"]]
    s3_values = vector([s["random_rank"] - s["uniform"] for s in erp_arms], 24)
    s3_result = describe(s3_values, full=True)
    archive_summary(checks, "ERP.S3_random_rank_minus_uniform", s3_result, s3)
    checks.macro("ErpSThreeMean", s3_result["mean"])
    checks.macro("ErpSThreeCi", s3_result["ci95"])
    intervals["ErpSThreeCi"] = ("ERP 随机同秩−uniform，探索性", s3_result["ci95"])
    checks.require()
    rows = {}
    for macro, (label, ci) in intervals.items():
        original = equivalence_status(ci, 0.01, **flags.get(macro, {}))
        decisions = {}
        for delta in DELTAS:
            decision = equivalence_status(ci, delta, **flags.get(macro, {}))
            decisions[str(delta)] = {"status": decision, "changed_vs_0.01": decision != original}
        rows[macro] = {
            "label": label, "ci95": ci, "minimum_delta": max(map(abs, ci)),
            "decisions": decisions,
        }
    return {"closed_band": True, "baseline_delta": 0.01, "intervals": rows,
            "erp_coprimary_raw_p_saved": raw_p, "erp_coprimary_holm_p_recomputed": holm}


def ni_cell(values, lower, margin):
    p = float(stats.ttest_1samp(values, -margin, alternative="greater").pvalue)
    bound_ok = lower > -margin
    return {"lower_ci_above_minus_margin": bound_ok, "p_one_sided": p, "passes": bound_ok and p < ALPHA}


def erp_analysis(checks):
    erp = load("erp")["retention"]["by_arm"]
    ica = load("ica")["all_trials_cleaned_minus_raw"]
    check_rows = {}
    for key in (*ERP_ARMS, *ICA_ARMS):
        is_erp = key in ERP_ARMS
        node = (erp if is_erp else ica)[key]
        label, tag = (ERP_ARMS if is_erp else ICA_ARMS)[key]
        values = vector(list(node["per_subject"].values()), 24)
        result = describe(values, full=True)
        archive_summary(checks, key, result, node)
        checks.exact(f"{key}.margin", 0.63, node["margin"])
        ni = ni_cell(values, result["ci95"][0], 0.63)
        p_saved = node["noninferiority_p"]
        rel_error = abs(ni["p_one_sided"] - p_saved) / abs(p_saved)
        checks.compare(f"{key}.noninferiority_p", ni["p_one_sided"], p_saved, atol=0.999999999e-9 * abs(p_saved))
        checks.exact(f"{key}.noninferiority_pass", ni["passes"], node["noninferiority_pass"])
        if is_erp:
            checks.exact(f"{key}.gate_passed", ni["passes"], node["gate_passed"])
            prefix = "ErpRet" + tag
            checks.macro(prefix, result["mean"])
            checks.macro(prefix + "Ci", result["ci95"])
            checks.macro(prefix + "P", ni["p_one_sided"])
            if tag in ("Sup", "Uni", "Gua", "Rank"):
                checks.macro(prefix + "Pass", "passes" if ni["passes"] else "fails")
        else:
            prefix = "Ica" + tag
            checks.macro(prefix, result["mean"], key="new_evidence")
            checks.macro(prefix + "Ci", result["ci95"], key="new_evidence")
            checks.macro(prefix + "Pass", "achieved" if ni["passes"] else "failed", key="new_evidence")
        check_rows[key] = (label, values, result, ni, rel_error)
    passed = sum(check_rows[key][3]["passes"] for key in ERP_ARMS)
    checks.macro("ErpRetArmsN", len(ERP_ARMS))
    checks.macro("ErpRetPassN", passed)
    checks.macro("ErpRetFailN", len(ERP_ARMS) - passed)
    checks.macro("IcaN", check_rows["ica_iclabel_eye"][2]["n"], key="new_evidence")
    checks.macro("IcaBothPass", "achieved" if all(check_rows[key][3]["passes"] for key in ICA_ARMS) else "failed",
                 key="new_evidence")
    checks.require()
    rows = {}
    for key, (label, values, result, ni, rel_error) in check_rows.items():
        rows[key] = {"label": label, "baseline": result, "p_relative_error_at_0.63": rel_error,
                     "margins": {str(m): ni if m == 0.63 else ni_cell(values, result["ci95"][0], m) for m in MARGINS}}
    return {"arms": rows}


def seed_groups(cells, sim_design):
    groups = defaultdict(dict)
    for cell in cells:
        seed = cell["seed"]
        condition = (cell["occupancy"], cell["sd_ratio"], cell["association"])
        if condition in groups[seed] or cell.get("excluded", False):
            raise ValueError(f"重复或已排除的仿真格：{seed} {condition}")
        groups[seed][condition] = cell
    conditions = {(o, r, a) for o in sim_design["occupancies"] for r in sim_design["sd_ratios"] for a in sim_design["associations"]}
    if len(conditions) != 18 or len(groups) != 20 or set(groups) != set(sim_design["seeds"]) or any(
        set(group) != conditions for group in groups.values()
    ):
        raise ValueError("仿真输入必须覆盖同一个 20 种子 × 18 条件网格")
    return {seed: [groups[seed][condition] for condition in sorted(conditions)] for seed in sorted(groups)}


def seed_means(groups, get):
    return vector([np.mean([get(cell) for cell in group]) for group in groups.values()], 20)


def simulation_baseline(checks, metrics):
    sim = load("simulation")
    groups = seed_groups(sim["cells"], sim["design"])
    checks.exact("simulation methods", sorted(sim["design"]["methods"]), sorted(SIM_METHODS))
    methods = {}
    for method, (_, tag) in SIM_METHODS.items():
        values = {}
        for metric in metrics:
            per_seed = seed_means(groups, lambda c: c["truth"][method][metric])
            checks.macro("Tru" + tag + SIM_METRICS[metric], float(per_seed.mean()))
            values[metric] = per_seed
        methods[method] = values
    return groups, methods


def t_summary(values, *, paired=False):
    n = len(values)
    mean = float(values.mean())
    half_width = float(stats.t.ppf(0.975, n - 1) * stats.sem(values))
    out = {"n_seeds": n, "mean": mean, "ci95": [mean - half_width, mean + half_width],
           "per_seed": values.tolist()}
    if paired:
        out["n_positive"] = int(np.count_nonzero(values > 0))
    return out


def simulation_uncertainty(checks):
    groups, truth = simulation_baseline(checks, SIM_METRICS)
    sim = load("simulation")
    archived = sim["results"]
    cells = archived["per_cell"]
    eval_groups = seed_groups(cells, sim["design"])
    if list(groups) != list(eval_groups):
        raise ValueError("真值表与判决率表的种子不一致")
    rates = {}
    for field, tag in (("false_benefit", "FB"), ("M1", "Mone")):
        for evaluator in ("guarded", "uniform"):
            values = seed_means(eval_groups, lambda c: c[field][evaluator])
            rates[field, evaluator] = values
            checks.macro(evaluator.title() + tag, float(values.mean()))
            checks.compare(f"simulation.{evaluator}.{field}_mean", float(values.mean()),
                           archived["overall_by_evaluator"][evaluator][field + "_mean"], atol=1e-15)
    pairs = defaultdict(list)
    for cell in cells:
        pairs[cell["occupancy"], cell["sd_ratio"]].append(cell["M1"]["uniform"] - cell["M1"]["guarded"])
    loads = [o * r**2 for o, r in sorted(pairs)]
    gaps = [float(np.median(pairs[key])) for key in sorted(pairs)]
    trend = stats.spearmanr(loads, gaps)
    for endpoint, value, suffix in (("rho", trend.statistic, "Rho"), ("p", trend.pvalue, "P")):
        checks.compare(f"simulation.M1_gap_vs_load.{endpoint}", float(value),
                       archived["mechanism_gate"]["M1_gap_vs_load"][endpoint], atol=1e-15)
        checks.macro("GapTrend" + suffix, float(value))
    checks.require()
    contrasts = {}
    for method in ("guarded_gevd_k4", "uniform_gevd_k4", "random_rank4"):
        contrasts[method + "_minus_raw_U"] = t_summary(truth[method]["U_equal"] - truth["raw"]["U_equal"], paired=True)
    for field in ("false_benefit", "M1"):
        contrasts["guarded_minus_uniform_" + field] = t_summary(rates[field, "guarded"] - rates[field, "uniform"], paired=True)
    return {
        "seeds": list(groups), "conditions_per_seed": 18,
        "table1": {method: {metric: t_summary(values) for metric, values in stats_by_metric.items()}
                   for method, stats_by_metric in truth.items()},
        "evaluator_means": {f"{field}_{evaluator}": float(values.mean()) for (field, evaluator), values in rates.items()},
        "paired_differences": contrasts, "gap_trend": {"rho": float(trend.statistic), "p": float(trend.pvalue)},
    }


def simulation_weights(checks):
    groups, base = simulation_baseline(checks, ("U_equal",))
    checks.require()
    for metric, (w_rho, w_delta) in {"U_w25_75": (0.25, 0.75), "U_w75_25": (0.75, 0.25)}.items():
        max_error = max(
            abs(truth[metric] - (w_rho * truth["rho_residual_ocular"] + w_delta * truth["delta_brain_distortion"]))
            for cells in groups.values() for cell in cells for truth in cell["truth"].values()
        )
        checks.compare(metric + " weight formula maximum absolute difference", max_error, 0., atol=1e-15)
    checks.require()
    rows = {}
    for metric, label in WEIGHTS.items():
        means = {}
        for method in SIM_METHODS:
            values = base[method]["U_equal"] if metric == "U_equal" else seed_means(groups, lambda c: c["truth"][method][metric])
            means[method] = float(values.mean())
        comparisons = {}
        for name, left, right in (("guarded_vs_raw", "guarded_gevd_k4", "raw"),
                                  ("oracle_k4_vs_k12", "oracle_gevd_k4", "overaggressive_k12")):
            diff = means[left] - means[right]
            higher = left if diff > 0 else right if diff < 0 else "tie"
            comparisons[name] = {"higher": higher, "left_minus_right": diff,
                                 "changed_vs_equal": bool(rows) and higher != rows["U_equal"]["comparisons"][name]["higher"]}
        rows[metric] = {"label": label, "means": means,
                        "order_low_to_high": sorted(means, key=means.get), "comparisons": comparisons}
    return {"weights": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Path for the recomputed results JSON")
    args = parser.parse_args()
    analyses = {
        "R1": lambda checks: geometry_analysis(checks, "aligned"),
        "R2": lambda checks: geometry_analysis(checks, "auroc_excess"),
        "R3": equivalence_analysis,
        "R4": erp_analysis,
        "R5": simulation_uncertainty,
        "R6": simulation_weights,
    }
    results = {}
    for key, run in analyses.items():
        checks = Checks()
        try:
            record = run(checks)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            record = {"status": "not_done", "error": str(exc)}
        else:
            record["status"] = "done"
        record["reproduction"] = checks.records
        results[key] = record
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(" ".join(f'{key}={item["status"]}' for key, item in results.items()))
    return int(any(item["status"] != "done" for item in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
