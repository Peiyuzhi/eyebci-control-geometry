"""Convert locally downloaded Eye-BCI BDF sessions to analysis NPZ files."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_prep import preprocess_session  # noqa: E402


def _one(args: tuple[Path, Path]) -> dict:
    sess_dir, out_npz = args
    try:
        info = preprocess_session(sess_dir, out_npz)
        info["subject"] = sess_dir.parent.name
        return info
    except Exception as e:
        return {"subject": sess_dir.parent.name, "stem": sess_dir.name, "error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Root containing Sxx/Sessxx directories")
    ap.add_argument("--paradigm", required=True, help="Paradigm name (MI or ME for this study)")
    ap.add_argument("--out", default="data/derived")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="Recompute existing NPZ outputs")
    args = ap.parse_args()

    src = Path(args.src)
    out_root = Path(args.out) / args.paradigm
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    for sess_dir in sorted(src.glob("S*/Sess*")):
        if not any(sess_dir.glob("*.bdf")):
            continue
        out_npz = out_root / sess_dir.parent.name / f"{sess_dir.name}.npz"
        if out_npz.exists() and not args.force:
            continue
        jobs.append((sess_dir, out_npz))

    print(f"[{args.paradigm}] 待处理 {len(jobs)} session -> {out_root}", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_one, j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            tag = (
                f"ERR {r['error'][:60]}"
                if "error" in r
                else f"{r['n_eeg_ch']}ch {r['dur_s']}s 试次={r['n_trials']} 眨眼={r['n_blinks']} 桥={r['n_bridge']}"
            )
            print(f"[{i}/{len(jobs)}] {r['subject']}/{r['stem']}: {tag}", flush=True)

    mpath = out_root / "manifest_local.json"
    old = json.load(open(mpath)) if mpath.exists() else []
    json.dump(old + results, open(mpath, "w"), indent=1, ensure_ascii=False)

    n_err = sum(1 for r in results if "error" in r)
    print(f"\n[{args.paradigm}] 完成 {len(results) - n_err}/{len(results)}，失败 {n_err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
