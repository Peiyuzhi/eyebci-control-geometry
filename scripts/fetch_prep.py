"""Prepare Eye-BCI EEG from BDF and synchronized event files.

The download entry point retrieves the public BDF conversions for selected
participants. For local data, call prep_local.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.thresholds import value

# Zenodo 记录号（2026-07-16 核验，全部 CC0、免账号）
RECORDS = {
    "SSVEP": 18978288,
    "MI": 18970793,
    "ME": 18971758,
    "P3004L": 18980192,
    "P3005L": 18982867,
}

# 非 EEG 通道（BDF 66ch 里剔掉这 6 个 -> 60 EEG）
EXCLUDE_NONEEG = ["CB1", "CB2", "M1", "M2", "HEO", "Trig"]

# 作者标注的缺陷/桥接通道（数据集文档）——只登记，不在此剔除（留给分析层决定）
AUTHOR_BAD = ["PO3", "F1", "POZ", "OZ", "F3", "O2", "P8", "PO7", "FC3", "P7", "P4"]

FS_TARGET = value("eyebci_resample_hz")
# 高通 0.1Hz 而非 1Hz：注视位置的角膜-视网膜慢电位主要在 1Hz 以下，1Hz 高通会把它连同
# 一部分眼动伪迹一起滤掉 —— 那等于"用滤波器预先清掉眼动，再声称是方法清的"，是送命题。
# 存得宽松，下游要 1Hz 可自行再滤；反之不可逆。
BP_LOW, BP_HIGH = value("eeg_bandpass_hz")

KEEP_PATTERNS = ("_sync.csv", "_tobii.csv", "_annotations.json", ".bdf")

TOBII_COLS = [
    "RecordingTimestamp",
    "GazeEventType",
    "GazeEventDuration",
    "FixationIndex",
    "SaccadeIndex",
    "SaccadicAmplitude",
    "GazePointX (ADCSpx)",
    "GazePointY (ADCSpx)",
    "PupilLeft",
    "PupilRight",
    "ValidityLeft",
    "ValidityRight",
]


def md5sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def zenodo_files(record: int) -> dict[str, dict]:
    import urllib.request

    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}") as r:
        meta = json.load(r)
    return {f["key"]: f for f in meta["files"]}


def download(url: str, dest: Path, expect_md5: str | None) -> bool:
    """curl 续传下载 + md5 校验。返回是否成功。"""
    for attempt in range(3):
        subprocess.run(
            [
                "curl",
                "-L",
                "-C",
                "-",
                "--retry",
                "3",
                "--retry-delay",
                "5",
                "-s",
                "-S",
                "-o",
                str(dest),
                url,
            ],
            check=False,
        )
        if not dest.exists():
            continue
        if expect_md5 is None:
            return True
        got = md5sum(dest)
        if got == expect_md5:
            return True
        print(f"    !! md5 不符 (试 {attempt + 1}/3): 期望 {expect_md5} 得到 {got}")
        dest.unlink(missing_ok=True)
    return False


def extract_needed(zip_path: Path, dest: Path) -> list[str]:
    """只解压需要的文件，跳过 phantom.avi(256MB) / phantom.xml(6MB) / eprime / xlsx。"""
    names = []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.endswith(KEEP_PATTERNS):
                z.extract(n, dest)
                names.append(n)
    return names


def blink_onsets_from_sync(sync_csv: Path) -> tuple[np.ndarray, int]:
    """从 sync.csv 取眨眼峰的时刻（秒）。返回 (onsets_s, n_rows)。

    Blinks 是 1 采样点的峰标记（非区间）。Time 从 0.001 起 = 1-indexed ms,
    故 0-based EEG 时间 = Time - 0.001。
    """
    s = pd.read_csv(sync_csv, usecols=["Time", "Blinks"], low_memory=False)
    b = pd.to_numeric(s["Blinks"], errors="coerce").fillna(0).values
    t = pd.to_numeric(s["Time"], errors="coerce").values
    onsets = t[b > 0] - 0.001
    return onsets.astype(np.float64), len(s)


def tobii_compact(tobii_csv: Path) -> dict | None:
    try:
        df = pd.read_csv(tobii_csv, low_memory=False)
    except Exception as e:  # 数据集文档记录约 6.5% 的眼动试次无法对齐，允许缺失。
        print(f"    tobii 读取失败({e})，跳过眼动列")
        return None
    cols = [c for c in TOBII_COLS if c in df.columns]
    out = {}
    for c in cols:
        v = df[c]
        if c == "GazeEventType":
            out["tobii_GazeEventType"] = v.astype(str).values.astype("U16")
        else:
            out["tobii_" + c.split(" ")[0]] = pd.to_numeric(
                v, errors="coerce"
            ).values.astype(np.float32)
    return out


def cues_segments(sync_csv: Path) -> dict:
    """从 sync.csv 的 `Cues` 列还原试次段（标签 + 起止秒）。**这是任务标签的可信来源。**

    实测（2026-07-16，S01）：`Cues` 是按屏幕刷新逐帧写的稀疏点标记（间隔中位数 7ms ≈143Hz），
    帧与帧之间是 NaN —— 因此必须【先丢 NaN 再分连续段】，直接对原列分段会得到 11 万个长度为 0 的碎段。

    还原结果与 ABCD 论文逐字吻合：
      SSVEP: Stimulus 2.15s(红箭头指示注视方向) -> Break 0.53s -> 频率段 4.45s -> Random 1.25s；
             每 session 40 试次，10/11/12/13 Hz 各 10 次，完全平衡。
      MI/ME: Fixation 2.13s -> Left/Right 4.25s -> Random ~1.3s；Left/Right 平衡。

    不使用 `*_annotations.json`：其 description 字段有模板残留嫌疑（SSVEP session 里写 'left_hand'）。
    """
    s = pd.read_csv(sync_csv, usecols=lambda c: c in ("Time", "Cues"), low_memory=False)
    if "Cues" not in s.columns:
        return {
            "cues_label": np.zeros(0, "U16"),
            "cues_t0": np.zeros(0, np.float64),
            "cues_t1": np.zeros(0, np.float64),
        }
    d = s.dropna(subset=["Cues"])
    c = d["Cues"].astype(str).values
    t = pd.to_numeric(d["Time"], errors="coerce").values
    if len(c) == 0:
        return {
            "cues_label": np.zeros(0, "U16"),
            "cues_t0": np.zeros(0, np.float64),
            "cues_t1": np.zeros(0, np.float64),
        }
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    ends = np.r_[starts[1:], len(c)]
    return {
        "cues_label": c[starts].astype("U16"),
        "cues_t0": t[starts].astype(np.float64),
        "cues_t1": t[ends - 1].astype(np.float64),
    }


def trig_events(raw, sfreq_orig: float) -> tuple[np.ndarray, np.ndarray]:
    """从原始采样率的 Trig 通道抽事件（上升沿时刻 + 取值）。

    返回 (t_seconds, value)。无 Trig 通道时返回空数组。
    """
    if "Trig" not in raw.ch_names:
        return np.zeros(0, np.float64), np.zeros(0, np.int32)
    tr = raw.get_data(picks=["Trig"])[0]
    tr = np.rint(tr).astype(np.int64)
    idx = np.flatnonzero(np.diff(tr) != 0) + 1  # 取值发生变化的样本
    idx = idx[tr[idx] != 0]  # 只留上升到非零的沿
    return idx.astype(np.float64) / sfreq_orig, tr[idx].astype(np.int32)


def sync_bridge(sync_csv: Path) -> dict:
    """EEG Time <-> Tobii RecordingTimestamp 的对齐桥。

    少数 session 的 sync.csv 没有 RecordingTimestamp 列（实测 SSVEP S03/Sess01 的 bis 补录、
    S06/Sess01）。这类 session 建不了 Tobii 时基桥 -> 注视探针不可用，但 EEG/Blinks/任务轴仍可用，
    因此返回空桥降级，而不是让整个 session 预处理失败。
    """
    head = pd.read_csv(sync_csv, nrows=0)
    if "RecordingTimestamp" not in head.columns:
        return {
            "bridge_eeg_t": np.zeros(0, np.float64),
            "bridge_tobii_rt": np.zeros(0, np.float64),
        }
    s = pd.read_csv(sync_csv, usecols=["Time", "RecordingTimestamp"], low_memory=False)
    rt = pd.to_numeric(s["RecordingTimestamp"], errors="coerce")
    t = pd.to_numeric(s["Time"], errors="coerce")
    m = rt.notna()
    return {
        "bridge_eeg_t": t[m].values.astype(np.float64),
        "bridge_tobii_rt": rt[m].values.astype(np.float64),
    }


def preprocess_session(sess_dir: Path, out_npz: Path) -> dict:
    bdfs = sorted(sess_dir.glob("*.bdf"))
    if not bdfs:
        raise FileNotFoundError(f"无 bdf: {sess_dir}")
    bdf = bdfs[0]
    stem = bdf.stem

    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose="ERROR")
    sfreq_orig = raw.info["sfreq"]
    n_times_orig = raw.n_times

    # Trig 必须在滤波/重采样【之前】按原始采样率取事件：重采样会把方波插值成斜坡，
    # 事件时刻不可复原。annotations.json 的 description 有模板残留嫌疑（实测写 'left_hand'），
    # 故硬件触发通道是任务标签的可信来源，必须留存。存事件而非波形，对重采样免疫。
    trig_t, trig_val = trig_events(raw, sfreq_orig)

    raw.filter(BP_LOW, BP_HIGH, verbose="ERROR").resample(FS_TARGET, verbose="ERROR")

    eeg_names = [c for c in raw.ch_names if c not in EXCLUDE_NONEEG]
    X = raw.get_data(picks=eeg_names).astype(np.float32)
    heo = (
        raw.get_data(picks=["HEO"]).astype(np.float32)
        if "HEO" in raw.ch_names
        else np.zeros((1, X.shape[1]), np.float32)
    )

    sync_csv = sess_dir / f"{stem}_sync.csv"
    blink_t, n_sync = blink_onsets_from_sync(sync_csv)
    payload = {
        "X": X,
        "heo": heo,
        "blink_t": blink_t,
        "trig_t": trig_t,
        "trig_val": trig_val,
        "ch_names": np.array(eeg_names, dtype="U8"),
        "sfreq": np.float64(FS_TARGET),
        "sfreq_orig": np.float64(sfreq_orig),
        "n_times_orig": np.int64(n_times_orig),
        "n_sync_rows": np.int64(n_sync),
        "author_bad": np.array(AUTHOR_BAD, dtype="U8"),
        "bp_low": np.float64(BP_LOW),
        "bp_high": np.float64(BP_HIGH),
    }
    payload.update(sync_bridge(sync_csv))
    payload.update(cues_segments(sync_csv))

    ann_json = sess_dir / f"{stem}_annotations.json"
    if ann_json.exists():
        payload["annotations"] = np.array(
            json.dumps(json.load(open(ann_json))), dtype=object
        )

    tob = sess_dir / f"{stem}_tobii.csv"
    if tob.exists():
        tc = tobii_compact(tob)
        if tc:
            payload.update(tc)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    task_cues = {"10 Hz", "11 Hz", "12 Hz", "13 Hz", "Left", "Right"}
    labs = payload["cues_label"]
    return {
        "stem": stem,
        "n_eeg_ch": len(eeg_names),
        "dur_s": round(X.shape[1] / FS_TARGET, 2),
        "n_blinks": int(len(blink_t)),
        "n_trials": int(sum(1 for x in labs if x in task_cues)),
        "n_bridge": int(len(payload["bridge_eeg_t"])),
        "npz_mb": round(out_npz.stat().st_size / 1e6, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradigm", default="SSVEP", choices=list(RECORDS))
    ap.add_argument("--subjects", default="1-31", help="Subject range such as 1-31, or a list such as 2,3,4")
    ap.add_argument("--out", default="data/derived")
    ap.add_argument("--tmp", default=None, help="Download workspace (default: .downloads under the output paradigm)")
    args = ap.parse_args()

    if "-" in args.subjects:
        a, b = args.subjects.split("-")
        subs = list(range(int(a), int(b) + 1))
    else:
        subs = [int(x) for x in args.subjects.split(",")]

    record = RECORDS[args.paradigm]
    out_root = Path(args.out) / args.paradigm
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(args.tmp) if args.tmp else out_root / ".downloads"
    tmp_root.mkdir(parents=True, exist_ok=True)

    files = zenodo_files(record)
    manifest_path = out_root / "manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}

    for si in subs:
        key = f"S{si:02d}.zip"
        if key not in files:
            print(f"[{args.paradigm}] {key} 记录中不存在，跳过")
            continue
        if key in manifest and manifest[key].get("ok"):
            print(f"[{args.paradigm}] {key} 已处理，跳过")
            continue

        finfo = files[key]
        expect = finfo["checksum"].split(":")[1]
        url = finfo["links"]["self"]
        zpath = tmp_root / key
        t0 = time.time()
        size_gb = finfo["size"] / 1e9
        print(f"[{args.paradigm}] {key} 下载中 ({size_gb:.2f} GB)...", flush=True)
        if not download(url, zpath, expect):
            print(f"[{args.paradigm}] {key} 下载/校验失败，跳过")
            manifest[key] = {"ok": False, "error": "download_or_md5_failed"}
            json.dump(manifest, open(manifest_path, "w"), indent=1, ensure_ascii=False)
            continue
        dl_s = time.time() - t0
        print(
            f"    下载完成 {dl_s:.0f}s ({size_gb * 1000 / max(dl_s, 1e-9):.1f} MB/s), md5 ✓",
            flush=True,
        )

        exdir = tmp_root / f"S{si:02d}_ex"
        shutil.rmtree(exdir, ignore_errors=True)
        extract_needed(zpath, exdir)
        zpath.unlink(missing_ok=True)

        sessions = []
        for sess_dir in sorted(p for p in exdir.iterdir() if p.is_dir()):
            try:
                info = preprocess_session(
                    sess_dir, out_root / f"S{si:02d}" / f"{sess_dir.name}.npz"
                )
                sessions.append(info)
                print(
                    f"    {sess_dir.name}: {info['n_eeg_ch']}ch {info['dur_s']}s "
                    f"眨眼={info['n_blinks']} -> {info['npz_mb']}MB",
                    flush=True,
                )
            except Exception as e:
                print(f"    {sess_dir.name} 预处理失败: {e}", flush=True)
                sessions.append({"stem": sess_dir.name, "error": str(e)})

        shutil.rmtree(exdir, ignore_errors=True)
        manifest[key] = {
            "ok": any("error" not in s for s in sessions),
            "md5": expect,
            "size_bytes": finfo["size"],
            "record": record,
            "sessions": sessions,
            "elapsed_s": round(time.time() - t0, 1),
        }
        json.dump(manifest, open(manifest_path, "w"), indent=1, ensure_ascii=False)
        print(f"[{args.paradigm}] {key} ✓ ({time.time() - t0:.0f}s)", flush=True)

    ok = sum(1 for v in manifest.values() if v.get("ok"))
    print(f"\n[{args.paradigm}] 完成 {ok}/{len(manifest)} 被试")
    return 0


if __name__ == "__main__":
    sys.exit(main())
