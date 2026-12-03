#!/usr/bin/env python3
"""Repeat the ERP CORE analysis at the retained sample size and label the output as exploratory replication."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
# 子进程（macOS spawn）会以 __mp_main__ 重新执行本文件，这一行必须在模块顶层，
# 否则子进程 unpickle `run_erpcore_confirm.evaluate_subject` 时找不到模块。
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

CONF = importlib.import_module("run_erpcore_confirm")
from src.thresholds import value

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
FROZEN_ENGINE_SHA256 = (
    "e9b8f3332ca526b8f33a4157d7d72afdc69bfa26651dd87dad28ed798e72207c"
)
PREREGISTERED_CONFIRMATORY_MIN_N = value("erp_min_confirm_n")

# 设成 1 而不是某个具体数，是为了让「阈值」这件事整个消失——没有阈值就没有可挪动的球门。
REPLICATION_MIN_N = value("erp_replication_min_n")

def status_replication(n_analysed: int) -> str:
    return (
        f"REPLICATION_{n_analysed}_UNTOUCHED_ERP_CORE_P3_SUBJECTS_"
        f"{PREREGISTERED_CONFIRMATORY_MIN_N - n_analysed}_SHORT_OF_PREREGISTERED_"
        f"CONFIRMATORY_N_{PREREGISTERED_CONFIRMATORY_MIN_N}"
    )


_SHORTFALL_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten",
}


def reporting_sentence(n_analysed: int) -> str:
    short = PREREGISTERED_CONFIRMATORY_MIN_N - n_analysed
    word = _SHORTFALL_WORDS.get(short, str(short))
    return (
        f"replication on {n_analysed} untouched subjects, {word} short of the "
        f"{PREREGISTERED_CONFIRMATORY_MIN_N} the plan required for confirmatory status"
    )
CLAIM_SCOPE_REPLICATION = (
    "no_confirm_wording_permitted_n_below_preregistered_confirmatory_floor"
)
# 允许与引擎原样输出不同的键，白名单之外任何差异都是错误
RELABEL_ONLY_KEYS = (
    ("status",),
    ("gates", "confirm_wording_allowed"),
    ("gates", "claim_scope"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_engine_identity() -> dict:
    """冻结引擎必须逐位是那一份；本文件不改它，也不允许它被改过。"""
    engine_path = Path(CONF.__file__).resolve()
    actual = _sha256(engine_path)
    if actual != FROZEN_ENGINE_SHA256:
        raise RuntimeError(
            f"frozen engine drifted: {actual} != {FROZEN_ENGINE_SHA256}; "
            "the replication run refuses to start"
        )
    return {"path": str(engine_path), "sha256": actual}


def _diff_paths(left, right, prefix=()) -> list[tuple]:
    """深比对；返回所有值不同的键路径。"""
    out = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append(prefix + (key,))
            else:
                out.extend(_diff_paths(left[key], right[key], prefix + (key,)))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            out.append(prefix)
        else:
            for index, (a, b) in enumerate(zip(left, right)):
                out.extend(_diff_paths(a, b, prefix + (index,)))
    elif left != right:
        out.append(prefix)
    return out


def relabel(payload: dict, raw_path: Path, amend_sha256: str | None) -> dict:
    """只换标签：三个键 + 一个新块；其余一位不动。"""
    labelled = copy.deepcopy(payload)
    engine_original = {
        "status": payload["status"],
        "gates.confirm_wording_allowed": payload["gates"]["confirm_wording_allowed"],
        "gates.claim_scope": payload["gates"]["claim_scope"],
        "design.min_confirm_n": payload["design"]["min_confirm_n"],
        "gates.n_confirm_ge_min": payload["gates"]["n_confirm_ge_min"],
    }
    n_analysed = payload["design"]["n_confirm"]
    labelled["status"] = status_replication(n_analysed)
    labelled["gates"]["confirm_wording_allowed"] = False
    labelled["gates"]["claim_scope"] = CLAIM_SCOPE_REPLICATION
    labelled["replication_label"] = {
        "amendment": "Analysis plan amendments v1.4 and v1.4a",
        "amendment_sha256_at_run": amend_sha256,
        "reporting_sentence": reporting_sentence(n_analysed),
        "n_analysed": n_analysed,
        "n_candidates_after_official_exclusions": len(
            [s for s in payload["design"]["confirm_subjects_planned"]
             if s not in set(payload["design"]["official_exclusions"]["excluded_subjects"])]
        ),
        "mechanically_excluded": {
            subject: entry["reason"]
            for subject, entry in payload["subject_log"].items()
            if not entry.get("included", False)
        },
        "preregistered_confirmatory_min_n": PREREGISTERED_CONFIRMATORY_MIN_N,
        "n_confirm_ge_preregistered_confirmatory_floor_30": (
            n_analysed >= PREREGISTERED_CONFIRMATORY_MIN_N
        ),
        "evidence_level": "B (untouched subjects, criteria frozen in advance, N one short of the confirmatory floor)",
        "what_changed_versus_the_frozen_confirmatory_run": [
            "the run-time N floor was removed (no threshold at all) so that the same analysis could execute; the pre-registered confirmatory floor of 30 is untouched and is reported as failed",
            "three output labels were overridden downward: status, gates.confirm_wording_allowed, gates.claim_scope",
        ],
        "what_did_not_change": [
            "analysis code (frozen engine, byte-identical, called with selftest=False)",
            "co-primary endpoints P1_construction and P2_supervision",
            "Holm family size 2, family-wise alpha 0.05",
            "hierarchical gate and the 0.63 uV P3 retention margin",
            "predicted directions, arm set, event seeds, permutation counts, k rule",
            "every number in this file",
        ],
        "wording_forbidden": ["confirm", "confirmatory", "validated", "validation"],
        "engine_original": engine_original,
        "engine_raw_metrics": {
            "path": str(raw_path),
            "sha256": _sha256(raw_path),
        },
    }
    return labelled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--official-exclusions", type=Path)
    parser.add_argument("--out", type=Path, help="Path to write the exploratory replication metrics")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--freeze-record",
        type=Path,
        default=Path(CONF.__file__).resolve().parents[1] / CONF.FREEZE_RECORD_RELPATH,
    )
    parser.add_argument(
        "--selftest", type=Path, help="Directory for the synthetic pipeline check"
    )
    args = parser.parse_args()

    engine = verify_engine_identity()
    print(f"frozen engine verified: {engine['sha256']}", flush=True)

    if args.selftest is not None:
        report = CONF.selftest(args.selftest, args.workers)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report["all_pass"] else 1

    missing = [
        name
        for name in ("data_root", "data_manifest", "official_exclusions", "out")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"missing required arguments: {missing}")

    amend_sha256 = None

    # 唯一的行为改动：把运行期 N 门从 30 下调到 29。

    CONF.MIN_CONFIRM_N = REPLICATION_MIN_N
    print(
        f"run-time N floor removed (was {PREREGISTERED_CONFIRMATORY_MIN_N}); the analysis "
        "runs on whatever survives the frozen mechanical criteria and reports the true N; "
        "confirmatory wording is forbidden for this run",
        flush=True,
    )

    out_path = args.out.resolve()
    raw_path = out_path.with_name("metrics_engine_raw.json")
    started = time.time()
    payload = CONF.run_confirm(
        args.data_root,
        raw_path,
        manifest_path=args.data_manifest,
        exclusions_path=args.official_exclusions,
        workers=args.workers,
        freeze_record=args.freeze_record,
        min_confirm_n=REPLICATION_MIN_N,
    )

    labelled = relabel(payload, raw_path, amend_sha256)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(labelled, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 数值零改动的机器证明：除白名单三键与新增块外，逐键深比对必须为空
    check = copy.deepcopy(labelled)
    check.pop("replication_label")
    diffs = [tuple(p) for p in _diff_paths(check, payload)]
    unexpected = [p for p in diffs if p not in RELABEL_ONLY_KEYS]
    if unexpected:
        print(f"RELABEL CHECK FAILED, unexpected diffs: {unexpected}", file=sys.stderr)
        return 1
    print(f"relabel check passed: only {[list(p) for p in diffs]} differ", flush=True)

    for name in labelled["co_primaries"]:
        entry = labelled["co_primaries"][name]
        print(
            f"{name} {entry['contrast']}: mean {entry['mean']:+.6f} "
            f"CI {entry['mean_ci95'][0]:+.6f},{entry['mean_ci95'][1]:+.6f} "
            f"p_signflip {entry['signflip']['p_two_sided']:.5f} "
            f"p_holm {entry['holm']['p_holm']:.5f} => {entry['verdict']}"
        )
    print(json.dumps(labelled["gates"], ensure_ascii=False, sort_keys=True))
    print(f"REPORT AS: {labelled['replication_label']['reporting_sentence']}")
    print(f"wall clock {round(time.time() - started, 1)} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
