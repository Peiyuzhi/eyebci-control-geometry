"""Recompute paper values from the archived analysis units."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from describe_seeds import FIELDS, METHODS, summarize
from run_validation import bootstrap as geometry_bootstrap
from scripts.run_erpcore_confirm import CO_PRIMARIES, FAMILY_ALPHA, contrast_summary, holm
from src.eval.attribution import subject_cluster_inference, task_noninferiority
from src.thresholds import value

ROOT = Path(__file__).resolve().parent
GEOMETRY = "experiments/EXP001-geometry/runs/r0003"
STRATA = "experiments/EXPA01-erp-eye-strata/runs/r0001/metrics.json"
ICA = "experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json"
SEED = value("bootstrap_seed")
RESAMPLES = value("bootstrap_resamples")
EVENT_SEEDS = list(range(value("event_seed_first"), value("event_seed_last") + 1))
EYE_SUBJECTS = ("S16", "S18", "S20", "S21", "S22", "S23", "S25", "S28", "S29", "S30", "S31")


def read(path):
    return json.loads((ROOT / path).read_text())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_macros():
    numbers = {}
    for path in ("numbers.tex", "generated/new_evidence.tex"):
        for line in (ROOT / path).read_text().splitlines():
            match = re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line)
            if match:
                key, val = match.groups()
                numbers[key] = re.sub(r"[$\\{}, ]", "", val) if "[" not in val else (
                    val.replace("$", "").replace("\\,", "").replace("{-}", "-")
                )
    return numbers


def hash_archive():
    entries = (ROOT / "archive.sha256").read_text().splitlines()
    failed = []
    for entry in entries:
        expected, path = entry.split("  ", 1)
        file = ROOT / path
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            failed.append(path)
    print(f"Archive SHA-256: {len(entries) - len(failed)}/{len(entries)} match")
    for path in failed:
        print(f"SHA-256 mismatch: {path}")
    return failed


def infer(values):
    return subject_cluster_inference(values, seed=SEED, n_resamples=RESAMPLES)


def noninfer(values, margin):
    return task_noninferiority(values, seed=SEED, n_resamples=RESAMPLES, margin=margin)


def eye_arrays(records):
    require([r["event_seed"] for r in records] == EVENT_SEEDS, "Eye-BCI event seed order")
    for row in records:
        require(tuple(s["subject"] for s in row["subjects"]) == EYE_SUBJECTS, "Eye-BCI participant order")
    arms = records[0]["subjects"][0]["probes"]
    return {
        arm: np.mean([[s["probes"][arm]["auroc_excess"] for s in row["subjects"]] for row in records], axis=0)
        for arm in arms
    }


def strata_values(archive, field, arm, stratum, subjects):
    return np.array([
        archive["per_subject"][sid][field][stratum][arm]
        - archive["per_subject"][sid][field][stratum]["raw"] for sid in subjects
    ])


def main():
    hash_failures = hash_archive()
    macros = read_macros()
    results = []

    def compare(name, expected, measured):
        results.append((name, str(expected), str(measured)))

    def macro(name, key, measured, digits=None):
        compare(name, macros[key], measured if digits is None else f"{measured:.{digits}f}")

    def interval(name, key, measured, digits):
        macro(name, key, "[" + ",".join(f"{edge:.{digits}f}" for edge in measured) + "]")

    def summary(name, prefix, stat, digits, ci_field="mean_ci95"):
        macro(name + " mean", prefix + "Mean", stat["mean"], digits)
        interval(name + " CI", prefix + "Ci", stat[ci_field], digits)

    eye = read("figure_data/eye_full.json")
    full = eye_arrays(eye["seed_records"])
    by_arm = read("figure_data/plot_data.json")["contrasts"]
    for arm in ("independent_eog", "fp1_derived", "guarded", "raw", "circular", "random_rank6"):
        stat = infer(full[arm] - full["uniform"])
        expected = by_arm[arm]
        compare(f"Fig. 2(a) {arm} mean", f"{expected['mean']:.4f}", f"{stat['mean']:.4f}")
        for edge, label in enumerate(("low", "high")):
            compare(f"Fig. 2(a) {arm} CI {label}", f"{expected['ci'][edge]:.4f}", f"{stat['mean_ci95'][edge]:.4f}")
    gu = full["guarded"] - full["uniform"]
    gu_stats = infer(gu)
    macro("§4.2 guarded−uniform mean", "GUmean", gu_stats["mean"], 4)
    interval("§4.2 guarded−uniform CI", "GUci", gu_stats["mean_ci95"], 4)
    macro("§4.2 guarded−uniform positive", "GUpositive", np.count_nonzero(gu > 0))
    previous = eye_arrays(read("figure_data/eye_matched.json")["seed_records"])
    prior = infer(previous["guarded"] - previous["uniform"])
    macro("§4.2 earlier labels mean", "PriorGUmean", prior["mean"], 4)
    interval("§4.2 earlier labels CI", "PriorGUci", prior["mean_ci95"], 4)
    for arm, key in (("uniform", "Uni"), ("circular", "Cir"), ("guarded", "Gua"), ("raw", "Raw")):
        stats = infer(full["independent_eog"] - full[arm])
        macro(f"§4.2 supervised−{arm} mean", f"Sup{key}mean", stats["mean"], 4)
        interval(f"§4.2 supervised−{arm} CI", f"Sup{key}ci", stats["mean_ci95"], 4)

    geometry = [read(f"{GEOMETRY}/{subject}.json") for subject in EYE_SUBJECTS]
    require(all([r["seed"] for r in g["records"]] == EVENT_SEEDS
                and s == g["subject"] for s, g in zip(EYE_SUBJECTS, geometry)), "geometry input order")
    for endpoint, prefix, digits in [("probe", "GeoProbe", 4), ("energy", "GeoEnergy", 3)]:
        arms = {
            arm: np.array([
                np.mean([
                    r["probes"][arm]["auroc_excess"] if endpoint == "probe"
                    else r["energy_ratio"][arm]["aligned"] for r in g["records"]
                ]) for g in geometry
            ])
            for arm in ("random_R", "random_rank6", "uniform")
        }
        pairs = [("random_R", "uniform", "RRvsU"), ("random_R", "random_rank6", "RRvsR")]
        if endpoint == "energy":
            pairs.append(("random_rank6", "uniform", "RvsU"))
        for left, right, key in pairs:
            diffs = arms[left] - arms[right]
            stat = geometry_bootstrap(diffs.tolist())
            panel = "Fig. 2(a)" if endpoint == "probe" and key == "RRvsU" else "Fig. 2(b)/§4.1"
            summary(f"{panel} {endpoint} {left}−{right}", prefix + key, stat, digits, "ci95")
            macro(f"{panel} {endpoint} {left}−{right} negative", prefix + key + "Neg", np.count_nonzero(diffs < 0))
            if endpoint == "energy" and left == "random_R":
                macro(f"{panel} energy {left}−{right} median", prefix + key + "Median", stat["median"], 3)

    erp = read("figure_data/erp.json")
    people = erp["per_subject"]
    subjects = [int(row["subject"].split("-")[1]) for row in people]
    require(subjects == sorted(subjects) and len(subjects) == len(set(subjects)), "ERP participant order")
    macro("ERP retained subjects", "ErpN", len(subjects))
    erp_stats = {}
    for name, left, right, _ in CO_PRIMARIES:
        diff = np.array([row["mean_seed_auroc_excess_by_arm"][left] -
                         row["mean_seed_auroc_excess_by_arm"][right] for row in people])
        erp_stats[name] = contrast_summary(diff, subjects, seed=SEED)
    p_adjusted = holm({name: stat["signflip"]["p_two_sided"] for name, stat in erp_stats.items()}, FAMILY_ALPHA)
    for name, prefix in zip(erp_stats, ("ErpPOne", "ErpPTwo"), strict=True):
        summary("ERP " + name, prefix, erp_stats[name], 4)
        p = p_adjusted[name]["p_holm"]
        macro("ERP " + name + " Holm p", prefix + "Holm", "<0.0001" if p < 0.0001 else f"{p:.4f}")

    erp_arms = ("eog_regression", "independent_eog", "uniform", "guarded", "circular", "random_rank")
    passes = 0
    for arm, prefix in zip(erp_arms, ("Eogreg", "Sup", "Uni", "Gua", "Circ", "Rank"), strict=True):
        diff = np.array([row["mean_seed_p3_mean_amplitude_uv_by_arm"][arm] -
                         row["mean_seed_p3_mean_amplitude_uv_by_arm"]["raw"] for row in people])
        stats = noninfer(diff, value("erp_retention_uv"))
        passes += stats["noninferiority_pass"]
        macro("ERP NI " + arm + " mean", "ErpRet" + prefix, stats["mean"], 2)
        interval("ERP NI " + arm + " CI", "ErpRet" + prefix + "Ci", stats["mean_ci95"], 2)
    compare("ERP noninferiority", macros["ErpRetPassN"] + "/" + macros["ErpRetArmsN"], f"{passes}/{len(erp_arms)}")

    strata = read(STRATA)
    ica = read(ICA)
    for archive, arcs, prefixes, field, only in [
        (strata, erp_arms, ("Eog", "Sup", "Uni", "Gua", "Cir", "Rank"), "by_stratum", "Strat"),
        (ica, ("ica_iclabel_eye", "ica_iclabel_tutorial"), ("Eye", "Tut"), "p3_by_stratum_uv", "Ica"),
    ]:
        ids = archive["design"]["subjects"]
        require(ids == sorted(ids), "ERP strata order")
        source = archive["subject_log"] if only == "Strat" else archive["per_subject"]
        names = ("eye_free", "eye_event")
        tags = {name: [sid for sid in ids if source[sid]["strata"][name]["estimable"]] for name in names}
        both = [sid for sid in tags["eye_free"] if sid in tags["eye_event"]]
        if only == "Strat":
            macro("Fig. 2(c) participants in both strata", "StratBothN", len(both))
            macro("ERP participants without estimable eye-event stratum", "StratNoEventN", len(ids) - len(tags["eye_event"]))
        for arm, prefix in zip(arcs, prefixes, strict=True):
            for stratum, suffix in zip(names, ("Free", "Event"), strict=True):
                stat = infer(strata_values(archive, field, arm, stratum, tags[stratum]))
                key = f"{only}{prefix}{suffix}"
                macro(f"Fig. 2(c) {arm} {stratum} mean", key, stat["mean"], 2)
                interval(f"Fig. 2(c) {arm} {stratum} CI", key + "Ci", stat["mean_ci95"], 2)
            stat = infer(strata_values(archive, field, arm, names[0], both) -
                         strata_values(archive, field, arm, names[1], both))
            key = f"{only}{prefix}Diff"
            macro(f"Fig. 2(c)/§4.4 {arm} paired mean", key, stat["mean"], 2)
            interval(f"Fig. 2(c)/§4.4 {arm} paired CI", key + "Ci", stat["mean_ci95"], 2)

    bnci = read("figure_data/bnci.json")
    people = bnci["per_subject"]
    require([row["subject"] for row in people] == [f"A{i:02d}" for i in range(1, 10)], "BNCI participant order")
    raw = np.array([row["balanced_accuracy"]["raw"] for row in people])
    macro("BNCI raw mean", "BnciRawMean", raw.mean(), 4)
    compare("BNCI above chance", macros["BnciAboveChance"] + "/" + macros["BnciN"], f"{np.count_nonzero(raw > value('bnci_chance'))}/{len(raw)}")
    passes = 0
    bnci_arms = ("eog_regression", "eog_calibration_projection", "random_rank3")
    for arm, prefix in zip(bnci_arms, ("RetEogRegression", "RetEogCalibrationProjection", "RetRandomRank"), strict=True):
        diffs = np.array([row["balanced_accuracy"][arm] for row in people]) - raw
        stat = noninfer(diffs, value("bnci_noninferiority_margin"))
        passes += stat["noninferiority_pass"]
        summary("BNCI " + arm, prefix, stat, 4)
        macro("BNCI " + arm + " one-sided p", prefix + "P", stat["noninferiority_p"], 4)
    compare("BNCI noninferiority", "0/3", f"{passes}/{len(bnci_arms)}")

    sim = read("figure_data/simulation.json")
    require(sim["design"]["seeds"] == EVENT_SEEDS, "simulation seed order")
    _, table = summarize(sim)
    for arm, _, prefix in METHODS:
        for field, suffix in FIELDS:
            macro(f"Table 1 {arm} {suffix}", "Tru" + prefix + suffix, table[arm][field]["mean"], 4)

    print("Paper item | Paper | Recomputed | Match")
    failed = 0
    for name, expected, measured in results:
        ok = expected == measured
        failed += not ok
        print(f"{name} | {expected} | {measured} | {'OK' if ok else 'MISMATCH'}")
    print(f"{'FAIL' if failed or hash_failures else 'PASS'}: {len(results) - failed}/{len(results)} paper checks matched")
    return int(bool(failed or hash_failures))


if __name__ == "__main__":
    raise SystemExit(main())
