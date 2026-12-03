"""Independently recompute geometry, ERP retention and simulation statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
G_PATH = ROOT / "experiments/EXP001-geometry/runs/r0003/metrics.json"
ERP_PATH = ROOT / "figure_data/erp.json"
ICA_PATH = ROOT / "experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json"
SIM_PATH = ROOT / "figure_data/simulation.json"
NUM_PATH = ROOT / "numbers.tex"

BOOT_SEED = 2026090299
BOOT_N = 20_000
EVENT_SEEDS = list(range(2026090201, 2026090221))
MARGINS = (0.3, 0.5, 0.63, 0.8, 1.0)
ALPHA = 0.05
TOL_ABS = 1e-12
TOL_REL_P = 1e-9
DROP = "S16"

CONTRASTS = {
    "random_R_minus_random_rank6": ("random_R", "random_rank6"),
    "random_R_minus_uniform": ("random_R", "uniform"),
    "random_rank6_minus_uniform": ("random_rank6", "uniform"),
}
LABEL = {
    "random_R_minus_random_rank6": "白化减欧氏",
    "random_R_minus_uniform": "白化减 uniform",
    "random_rank6_minus_uniform": "欧氏减 uniform",
}
B1_CONTRASTS = ("random_R_minus_random_rank6", "random_R_minus_uniform")
B2_CONTRASTS = (
    "random_R_minus_random_rank6",
    "random_rank6_minus_uniform",
    "random_R_minus_uniform",
)
# 稿内已发表值（字符串，按给出的小数位比对）
PUBLISHED_B1 = {
    "random_R_minus_random_rank6": {
        "mean": "0.172",
        "ci95": ["0.038", "0.408"],
        "median": "0.047",
        "n_positive": 11,
    },
    "random_R_minus_uniform": {"mean": "0.005", "median": "-0.096", "n_negative": 10},
}
PUBLISHED_B2 = {
    "random_R_minus_random_rank6": {"mean": "-0.0336", "ci95": ["-0.0629", "-0.0081"]},
    "random_rank6_minus_uniform": {"mean": "0.0220", "ci95": ["0.0054", "0.0404"]},
    "random_R_minus_uniform": {"mean": "-0.0115", "ci95": ["-0.0428", "0.0197"]},
}
ERP_ARMS = (
    "circular",
    "eog_regression",
    "guarded",
    "independent_eog",
    "random_rank",
    "uniform",
)
ICA_ARMS = ("ica_iclabel_eye", "ica_iclabel_tutorial")
# 仿真方法键 -> numbers.tex 宏名片段
SIM_METHOD_MACRO = {
    "raw": "Raw",
    "guarded_gevd_k4": "Guagevd",
    "uniform_gevd_k4": "Unigevd",
    "oracle_gevd_k4": "Oracle",
    "eog_regression": "Eogreg",
    "random_rank4": "Randfour",
    "overaggressive_k12": "Overagg",
}
SIM_FIELD_MACRO = {
    "U_equal": "U",
    "rho_residual_ocular": "Rho",
    "delta_brain_distortion": "Delta",
}
SIM_PAIRS = {
    "guarded_minus_raw": ("guarded_gevd_k4", "raw"),
    "uniform_minus_raw": ("uniform_gevd_k4", "raw"),
}


def sha256(path: Path) -> str:
    """Return the sha256 hex digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boot_ci(x: np.ndarray) -> list[float]:
    """Subject-level percentile bootstrap of the mean (fresh generator per call, as in the original)."""
    n = len(x)
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_N, n))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize(names: list[str], x: np.ndarray) -> dict:
    """Mean, median, bootstrap CI and sign counts for one vector of subject values."""
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "ci95": boot_ci(x),
        "n_positive": int((x > 0).sum()),
        "n_negative": int((x < 0).sum()),
        "n_zero": int((x == 0).sum()),
        "subjects": names,
        "per_subject": [float(v) for v in x],
    }


def fmt_as(value: float, published: str) -> str:
    """Format value with the same number of decimals as the published string."""
    d = len(published.split(".")[1])
    s = f"{value:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def check_published(summary: dict, pub: dict) -> dict:
    """Compare a summary against rounded published values; return per-field match info."""
    out = {}
    for key, want in pub.items():
        if key == "ci95":
            got = [fmt_as(v, w) for v, w in zip(summary["ci95"], want)]
            out[key] = {
                "published": want,
                "reproduced": got,
                "match": got == want,
                "abs_diff": [abs(v - float(w)) for v, w in zip(summary["ci95"], want)],
            }
        elif isinstance(want, int):
            out[key] = {
                "published": want,
                "reproduced": summary[key],
                "match": summary[key] == want,
            }
        else:
            got = fmt_as(summary[key], want)
            out[key] = {
                "published": want,
                "reproduced": got,
                "match": got == want,
                "abs_diff": abs(summary[key] - float(want)),
            }
    return out


def check_stored(summary: dict, stored: dict) -> dict:
    """Compare a summary against the stored full-precision comparison block."""
    d = {
        "mean": abs(summary["mean"] - stored["mean"]),
        "median": abs(summary["median"] - stored["median"]),
        "ci95_lo": abs(summary["ci95"][0] - stored["ci95"][0]),
        "ci95_hi": abs(summary["ci95"][1] - stored["ci95"][1]),
    }
    counts = (
        summary["n_positive"] == stored["n_positive"] and summary["n"] == stored["n"]
    )
    return {
        "abs_diff": d,
        "counts_match": counts,
        "match": counts and max(d.values()) <= TOL_ABS,
    }


def geometry_subject_means(
    G: dict, endpoint: str
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Per-subject seed-averaged arm values rebuilt from subjects[].records[]."""
    names, arm_vals = (
        [],
        {a: [] for a in ("raw", "uniform", "random_rank6", "random_R")},
    )
    for subj in G["subjects"]:
        recs = subj["records"]
        if [r["seed"] for r in recs] != EVENT_SEEDS:
            raise ValueError(f"{subj['subject']}: seed list differs from EVENT_SEEDS")
        names.append(subj["subject"])
        for arm in arm_vals:
            if endpoint == "aligned":
                vals = [r["energy_ratio"][arm]["aligned"] for r in recs]
            else:
                vals = [r["probes"][arm]["auroc_excess"] for r in recs]
            arm_vals[arm].append(float(np.mean(vals)))
    return names, {a: np.asarray(v) for a, v in arm_vals.items()}


def geometry_block(
    G: dict, endpoint: str, contrasts: tuple[str, ...], published: dict
) -> dict:
    """B1/B2: rebuild per-subject contrasts from records, reproduce, then drop-S16 and leave-one-out."""
    stored = G["comparisons"][endpoint]
    names, arms = geometry_subject_means(G, endpoint)
    if names != [s["subject"] for s in G["subjects"]]:
        raise ValueError("subject order mismatch")
    arm_dev = {
        a: float(np.max(np.abs(v - np.asarray(stored["arm_means"][a]["per_subject"]))))
        for a, v in arms.items()
    }
    out = {
        "source": "subjects[].records[] (seed-averaged per subject, then contrast)",
        "subjects": names,
        "arm_per_subject_max_abs_dev_vs_stored": arm_dev,
        "contrasts": {},
    }
    keep = [i for i, s in enumerate(names) if s != DROP]
    for name in contrasts:
        a, b = CONTRASTS[name]
        x = arms[a] - arms[b]
        dev = float(
            np.max(np.abs(x - np.asarray(stored["contrasts"][name]["per_subject"])))
        )
        full = summarize(names, x)
        rep = {
            "stored": check_stored(full, stored["contrasts"][name]),
            "published": check_published(full, published[name]),
            "per_subject_max_abs_dev_vs_stored": dev,
        }
        ok = rep["stored"]["match"] and all(
            v["match"] for v in rep["published"].values()
        )
        entry = {
            "label": LABEL[name],
            "reproduced": ok,
            "reproduction": rep,
            "full": full,
        }
        if ok:
            entry["drop_" + DROP] = summarize([names[i] for i in keep], x[keep])
            loo = {names[i]: float(np.delete(x, i).mean()) for i in range(len(x))}
            lo_s, hi_s = min(loo, key=loo.get), max(loo, key=loo.get)
            entry["leave_one_out_means"] = {
                "per_dropped_subject": loo,
                "min": loo[lo_s],
                "min_dropped": lo_s,
                "max": loo[hi_s],
                "max_dropped": hi_s,
            }
        else:
            entry["stopped"] = "reproduction failed; new numbers not computed"
        out["contrasts"][name] = entry
    return out


def noninferiority(x: np.ndarray, ci: list[float], margin: float) -> dict:
    """Bootstrap lower bound vs -margin and one-sided t test of H0: mean <= -margin."""
    p = float(stats.ttest_1samp(x + margin, 0.0, alternative="greater").pvalue)
    lower_ok = ci[0] > -margin
    return {
        "margin": margin,
        "ci95_lower": ci[0],
        "lower_gt_neg_margin": bool(lower_ok),
        "t_p_one_sided": p,
        "p_lt_alpha": bool(p < ALPHA),
        "passed": bool(lower_ok and p < ALPHA),
    }


def b3_arm(block: dict, gate_key: str) -> dict:
    """B3 for one arm: reproduce the stored 0.63 decision, then scan margins."""
    names = list(block["per_subject"].keys())
    x = np.asarray(list(block["per_subject"].values()), dtype=float)
    ci = boot_ci(x)
    at063 = noninferiority(x, ci, 0.63)
    sp = block["noninferiority_p"]
    rep = {
        "stored_margin": block["margin"],
        "stored_bootstrap_seed": block["bootstrap_seed"],
        "stored_bootstrap_resamples": block["bootstrap_resamples"],
        "stored_mean": block["mean"],
        "mean_abs_dev": abs(float(x.mean()) - block["mean"]),
        "stored_ci95": list(block["mean_ci95"]),
        "ci95_abs_dev": [abs(c - s) for c, s in zip(ci, block["mean_ci95"])],
        "stored_noninferiority_p": sp,
        "p_rel_dev": abs(at063["t_p_one_sided"] - sp) / sp,
        "stored_gate_key": gate_key,
        "stored_gate": block[gate_key],
        "reproduced_gate": at063["passed"],
    }
    rep["match"] = (
        block["margin"] == 0.63
        and block["bootstrap_seed"] == BOOT_SEED
        and block["bootstrap_resamples"] == BOOT_N
        and rep["mean_abs_dev"] <= TOL_ABS
        and max(rep["ci95_abs_dev"]) <= TOL_ABS
        and rep["p_rel_dev"] <= TOL_REL_P
        and rep["stored_gate"] == rep["reproduced_gate"]
    )
    out = {
        "n": len(x),
        "mean": float(x.mean()),
        "ci95": ci,
        "subjects": names,
        "reproduced": rep["match"],
        "reproduction_at_0.63": rep,
    }
    if rep["match"]:
        out["by_margin"] = [noninferiority(x, ci, m) for m in MARGINS]
    else:
        out["stopped"] = "reproduction failed; margin scan not computed"
    return out


def b3(erp: dict, ica: dict) -> dict:
    """B3 non-inferiority margin scan over six ERP arms and two ICA arms."""
    arms = {a: b3_arm(erp["retention"]["by_arm"][a], "gate_passed") for a in ERP_ARMS}
    arms.update(
        {
            a: b3_arm(ica["all_trials_cleaned_minus_raw"][a], "noninferiority_pass")
            for a in ICA_ARMS
        }
    )
    return {"margins": list(MARGINS), "alpha": ALPHA, "arms": arms}


def t_ci(x: np.ndarray) -> dict:
    """Mean with a two-sided 95% t interval (df = n-1)."""
    n, m, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci95_t": [m - half, m + half]}


def parse_tru_macros(text: str) -> dict[str, str]:
    """Extract \\Tru<Method><Field> macro values from numbers.tex."""
    found = dict(re.findall(r"\\newcommand\{\\(Tru[A-Za-z]+)\}\{([^}]*)\}", text))
    return {k: v.replace("$-$", "-") for k, v in found.items()}


def b4(sim: dict, numbers_tex: str) -> dict:
    """B4: seed-level means of truth metrics, reproduce Tru* macros, then t intervals and paired differences."""
    seeds = sim["design"]["seeds"]
    cells_by_seed = {s: [c for c in sim["cells"] if c["seed"] == s] for s in seeds}
    for s, cs in cells_by_seed.items():
        conds = {(c["association"], c["occupancy"], c["sd_ratio"]) for c in cs}
        if len(cs) != 18 or len(conds) != 18:
            raise ValueError(f"seed {s}: expected 18 distinct conditions")
    seed_means = {
        m: {
            f: np.asarray(
                [np.mean([c["truth"][m][f] for c in cells_by_seed[s]]) for s in seeds]
            )
            for f in SIM_FIELD_MACRO
        }
        for m in SIM_METHOD_MACRO
    }
    macros = parse_tru_macros(numbers_tex)
    rep = {}
    for m, mm in SIM_METHOD_MACRO.items():
        for f, fm in SIM_FIELD_MACRO.items():
            key = f"Tru{mm}{fm}"
            val = float(seed_means[m][f].mean())
            got = fmt_as(val, macros[key])
            rep[key] = {
                "method": m,
                "field": f,
                "published": macros[key],
                "reproduced": got,
                "full_precision": val,
                "match": got == macros[key],
            }
    ok = all(v["match"] for v in rep.values())
    out = {
        "method_key_to_macro": SIM_METHOD_MACRO,
        "field_key_to_macro": SIM_FIELD_MACRO,
        "seeds": seeds,
        "n_cells": len(sim["cells"]),
        "reproduced": ok,
        "reproduction": rep,
    }
    if ok:
        out["U_equal_by_method"] = {
            m: {
                **t_ci(seed_means[m]["U_equal"]),
                "seed_means": [float(v) for v in seed_means[m]["U_equal"]],
            }
            for m in SIM_METHOD_MACRO
        }
        out["paired_U_equal"] = {}
        for name, (a, b) in SIM_PAIRS.items():
            d = seed_means[a]["U_equal"] - seed_means[b]["U_equal"]
            out["paired_U_equal"][name] = {
                **t_ci(d),
                "n_positive": int((d > 0).sum()),
                "n_negative": int((d < 0).sum()),
                "per_seed": [float(v) for v in d],
            }
    else:
        out["stopped"] = "reproduction failed; new numbers not computed"
    return out


# ---------- Markdown ----------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Path for the recomputed results JSON")
    args = parser.parse_args()
    inputs = {
        f"<local>/{p.relative_to(ROOT).as_posix()}": sha256(p)
        for p in (G_PATH, ERP_PATH, ICA_PATH, SIM_PATH, NUM_PATH)
    }
    G = json.loads(G_PATH.read_text())
    erp = json.loads(ERP_PATH.read_text())
    ica = json.loads(ICA_PATH.read_text())
    sim = json.loads(SIM_PATH.read_text())
    res = {
        "meta": {
            "bootstrap_seed": BOOT_SEED,
            "bootstrap_resamples": BOOT_N,
            "margins": list(MARGINS),
            "alpha": ALPHA,
            "dropped_subject": DROP,
            "input_sha256": inputs,
        },
        "B1": geometry_block(G, "aligned", B1_CONTRASTS, PUBLISHED_B1),
        "B2": geometry_block(G, "auroc_excess", B2_CONTRASTS, PUBLISHED_B2),
        "B3": b3(erp, ica),
        "B4": b4(sim, NUM_PATH.read_text()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    flags = {
        "B1": all(e["reproduced"] for e in res["B1"]["contrasts"].values()),
        "B2": all(e["reproduced"] for e in res["B2"]["contrasts"].values()),
        "B3": all(e["reproduced"] for e in res["B3"]["arms"].values()),
        "B4": res["B4"]["reproduced"],
    }
    print("reproduced:", flags, "results sha256:", sha256(args.out))
    return int(not all(flags.values()))


if __name__ == "__main__":
    raise SystemExit(main())
