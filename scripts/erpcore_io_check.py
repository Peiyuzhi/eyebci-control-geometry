#!/usr/bin/env python3
"""Check ERP CORE P3 file integrity and the signal format of the five I/O participants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_erpcore_confirm as confirm

IO_ONLY_SUBJECTS = confirm.IO_ONLY_SUBJECTS
CONFIRM_SUBJECTS = confirm.CONFIRM_SUBJECTS
ALL_SUBJECTS = IO_ONLY_SUBJECTS + CONFIRM_SUBJECTS
SCALE_WINDOW_S = 60.0  # 幅度量纲检查只看前 60 s
SCALE_BAND_HZ = (1.0, 45.0)
SCALE_RANGE_UV = (1.0, 300.0)  # 头皮 EEG 稳健 SD 合理范围（µV）；越界 = 单位/量纲错
STIMULUS_COUNT_RANGE = (100, 300)  # 论文 200 试次
TARGET_FRACTION_RANGE = (0.10, 0.30)  # 论文 p = .2
PAIRED_RESPONSE_MIN_FRACTION = 0.5
MIN_SOA_S = confirm.EPOCH_TMAX_S - confirm.EPOCH_TMIN_S  # epoch 不得互相重叠
BLINK_BAND_HZ = (1.0, 10.0)
BLINK_Z_THRESHOLD = 6.0
BLINK_MIN_DISTANCE_S = 0.3
BLINK_TOP_K = 30
BLINK_POSITIVE_MIN_FRACTION = 0.8
BLINK_MIN_COUNT = 5


def _row(subject: int | str, check: str, status: str, detail: str) -> dict:
    return {
        "subject": subject if isinstance(subject, str) else f"sub-{subject:03d}",
        "check": check,
        "status": status,
        "detail": detail,
    }


def _file_checks(root: Path, subject: int) -> tuple[list[dict], Path | None]:
    try:
        path = confirm.discover_subject_file(root, subject)
    except FileNotFoundError as exc:
        return [_row(subject, "file_exists", "FAIL", str(exc))], None
    rows = [_row(subject, "file_exists", "PASS", str(path))]
    companions = confirm.companion_files(path)
    needed = {".set": [".fdt"], ".vhdr": [".eeg", ".vmrk"]}[path.suffix.lower()]
    suffixes = {file.suffix.lower() for file in companions}
    missing = [suffix for suffix in needed if suffix not in suffixes]
    if path.suffix.lower() == ".set" and missing:
        # EEGLAB 允许把数据内嵌在 .set 里；缺 .fdt 记 INFO 由读取阶段裁决
        rows.append(
            _row(
                subject,
                "companion_files",
                "INFO",
                f"no .fdt beside {path.name}; data may be embedded",
            )
        )
    elif missing:
        rows.append(
            _row(
                subject,
                "companion_files",
                "FAIL",
                f"missing {missing} beside {path.name}",
            )
        )
    else:
        rows.append(
            _row(
                subject,
                "companion_files",
                "PASS",
                ", ".join(file.name for file in companions),
            )
        )
    total = sum(file.stat().st_size for file in companions)
    rows.append(
        _row(subject, "bytes", "INFO", f"{total} bytes over {len(companions)} files")
    )
    return rows, path


def _robust_sd(values: np.ndarray) -> float:
    centre = np.median(values)
    return float(1.4826 * np.median(np.abs(values - centre)))


def _signal_checks(record: confirm.P3Record) -> list[dict]:
    """只允许 001–005；任何 confirm 被试进来立即抛错（PLAN §0）。"""
    if record.subject not in IO_ONLY_SUBJECTS:
        raise RuntimeError(
            f"signal-level checks are forbidden for confirm subject {record.subject}"
        )
    from scipy.signal import butter, find_peaks, sosfiltfilt

    subject = record.subject
    rows = []
    fs = record.sfreq_raw
    rows.append(
        _row(
            subject,
            "sfreq_1024",
            "PASS" if abs(fs - confirm.RAW_SFREQ_HZ) < 1e-6 else "FAIL",
            f"{fs} Hz",
        )
    )
    required = confirm.SCALP_30 + confirm.EOG_RAW_CHANNELS
    extra = [name for name in record.ch_names if name not in required]
    rows.append(
        _row(
            subject,
            "channels_present",
            "PASS",
            f"{len(required)} required channels present; extra: {extra or 'none'}",
        )
    )

    raw = record.raw
    data = (
        raw.get_data(
            picks=list(confirm.SCALP_30), tmax=min(SCALE_WINDOW_S, raw.times[-1])
        )
        * 1e6
    )
    sos = butter(4, SCALE_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, data, axis=1)
    scale = float(np.median([_robust_sd(channel) for channel in filtered]))
    scale_ok = SCALE_RANGE_UV[0] <= scale <= SCALE_RANGE_UV[1]
    rows.append(
        _row(
            subject,
            "scale_microvolt",
            "PASS" if scale_ok else "FAIL",
            f"median robust SD {scale:.2f} µV (1–45 Hz, first {SCALE_WINDOW_S:.0f} s)",
        )
    )

    codes = set(int(code) for code in record.stimulus_codes)
    n_stim = int(len(record.stimulus_times))
    rows.append(
        _row(
            subject,
            "stimulus_codes_subset",
            "PASS" if codes <= confirm.STIMULUS_CODES else "FAIL",
            f"observed {sorted(codes)}",
        )
    )
    rows.append(
        _row(
            subject,
            "stimulus_count",
            "PASS"
            if STIMULUS_COUNT_RANGE[0] <= n_stim <= STIMULUS_COUNT_RANGE[1]
            else "FAIL",
            f"{n_stim} stimuli",
        )
    )
    fraction = float(np.mean(record.is_target)) if n_stim else float("nan")
    rows.append(
        _row(
            subject,
            "target_fraction",
            "PASS"
            if TARGET_FRACTION_RANGE[0] <= fraction <= TARGET_FRACTION_RANGE[1]
            else "FAIL",
            f"{fraction:.3f} (codes {sorted(confirm.TARGET_CODES)})",
        )
    )
    response_codes = set(int(code) for code in record.response_codes)
    rows.append(
        _row(
            subject,
            "response_codes_subset",
            "PASS"
            if response_codes <= {confirm.RESPONSE_CORRECT, confirm.RESPONSE_INCORRECT}
            else "FAIL",
            f"observed {sorted(response_codes)}",
        )
    )
    paired = float(np.mean(record.is_correct)) if n_stim else float("nan")
    rows.append(
        _row(
            subject,
            "paired_correct_response_fraction",
            "PASS" if paired >= PAIRED_RESPONSE_MIN_FRACTION else "FAIL",
            f"{paired:.3f} of stimuli followed by code {confirm.RESPONSE_CORRECT} within {confirm.RESPONSE_WINDOW_S} s",
        )
    )
    if n_stim > 1:
        soa = float(np.min(np.diff(record.stimulus_times)))
        rows.append(
            _row(
                subject,
                "min_soa",
                "PASS" if soa >= MIN_SOA_S else "FAIL",
                f"{soa:.3f} s (epoch length {MIN_SOA_S:.1f} s)",
            )
        )
    duration = float(raw.times[-1])
    first_ok = float(record.stimulus_times.min() + confirm.EPOCH_TMIN_S) >= 0.0
    last_ok = float(record.stimulus_times.max() + confirm.EPOCH_TMAX_S) <= duration
    rows.append(
        _row(
            subject,
            "epochs_inside_recording",
            "PASS" if first_ok and last_ok else "FAIL",
            f"recording {duration:.1f} s; stimuli span {record.stimulus_times.min():.1f}–{record.stimulus_times.max():.1f} s",
        )
    )
    rows.append(
        _row(
            subject,
            "duration",
            "PASS" if duration >= n_stim * MIN_SOA_S else "FAIL",
            f"{duration:.1f} s for {n_stim} stimuli",
        )
    )

    eog = (
        raw.get_data(
            picks=[confirm.VEOG_BLINK_POSITIVE[0], confirm.VEOG_BLINK_POSITIVE[1]]
        )
        * 1e6
    )
    veog = eog[0] - eog[1]
    sos = butter(4, BLINK_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, veog)
    centre = np.median(filtered)
    mad = np.median(np.abs(filtered - centre))
    if mad <= 0:
        rows.append(
            _row(subject, "veog_blink_polarity", "FAIL", "flat VEOG derivation")
        )
    else:
        z = 0.6745 * (filtered - centre) / mad
        peaks, properties = find_peaks(
            np.abs(z),
            height=BLINK_Z_THRESHOLD,
            distance=max(1, int(round(BLINK_MIN_DISTANCE_S * fs))),
        )
        if len(peaks) < BLINK_MIN_COUNT:
            rows.append(
                _row(
                    subject,
                    "veog_blink_polarity",
                    "FAIL",
                    f"only {len(peaks)} blink-like transients (|z| >= {BLINK_Z_THRESHOLD})",
                )
            )
        else:
            top = peaks[np.argsort(properties["peak_heights"])[::-1][:BLINK_TOP_K]]
            positive = float(np.mean(z[top] > 0))
            rows.append(
                _row(
                    subject,
                    "veog_blink_polarity",
                    "PASS" if positive >= BLINK_POSITIVE_MIN_FRACTION else "FAIL",
                    f"{positive:.2f} of top-{len(top)} transients positive on {confirm.VEOG_BLINK_POSITIVE[0]} - {confirm.VEOG_BLINK_POSITIVE[1]}; {len(peaks)} transients total",
                )
            )
    heog = raw.get_data(picks=[confirm.HEOG_BIPOLAR[0], confirm.HEOG_BIPOLAR[1]]) * 1e6
    heog = heog[0] - heog[1]
    try:
        n_plus = len(confirm.detect_eog_event_times(heog, fs))
        n_minus = len(confirm.detect_eog_event_times(-heog, fs))
        rows.append(
            _row(
                subject,
                "heog_transients",
                "INFO",
                f"frozen detector: {n_plus} positive / {n_minus} negative transients on {confirm.HEOG_BIPOLAR[0]} - {confirm.HEOG_BIPOLAR[1]}",
            )
        )
    except ValueError as exc:
        rows.append(_row(subject, "heog_transients", "FAIL", str(exc)))
    rows.append(_row(subject, "event_source", "INFO", record.event_source))
    return rows


def _scan_official_scripts(scripts_dir: Path | None) -> list[dict]:
    """检索事件码时移；只报告命中的行。"""
    if scripts_dir is None or not scripts_dir.exists():
        return [
            _row(
                "scripts",
                "event_shift_in_official_scripts",
                "INFO",
                "no scripts directory given / found; verify STIMULUS_EVENT_SHIFT_S by hand",
            )
        ]
    hits = []
    for file in sorted(scripts_dir.rglob("*.m")):
        try:
            for number, line in enumerate(
                file.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                if "shift" in line.lower():
                    hits.append(f"{file.name}:{number}: {line.strip()[:120]}")
        except OSError:
            continue
    detail = " | ".join(hits[:8]) if hits else "no 'shift' lines found in *.m"
    return [
        _row(
            "scripts",
            "event_shift_in_official_scripts",
            "INFO",
            f"frozen constant {confirm.STIMULUS_EVENT_SHIFT_S * 1000:.0f} ms; {detail}",
        )
    ]


def _exclusion_rows(path: Path | None) -> list[dict]:
    if path is None:
        return [
            _row(
                "exclusions",
                "official_exclusions_file",
                "INFO",
                "not given; confirm N cannot be computed yet",
            )
        ]
    try:
        payload = confirm.load_official_exclusions(path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return [
            _row(
                "exclusions",
                "official_exclusions_file",
                "FAIL",
                f"{type(exc).__name__}: {exc}",
            )
        ]
    excluded = set(payload["excluded_subjects"])
    n_confirm = len([s for s in CONFIRM_SUBJECTS if s not in excluded])
    return [
        _row(
            "exclusions",
            "official_exclusions_file",
            "PASS",
            f"{len(excluded)} excluded ({sorted(excluded)}); source {payload['source_file']}",
        ),
        _row(
            "exclusions",
            "confirm_n_ge_30",
            "PASS" if n_confirm >= confirm.MIN_CONFIRM_N else "FAIL",
            f"confirm N = {n_confirm} of {len(CONFIRM_SUBJECTS)} planned",
        ),
    ]


def run_check(
    root: Path,
    *,
    subjects: tuple[int, ...],
    scripts_dir: Path | None,
    exclusions: Path | None,
) -> list[dict]:
    rows = []
    for subject in subjects:
        file_rows, path = _file_checks(root, subject)
        rows.extend(file_rows)
        if path is None or subject not in IO_ONLY_SUBJECTS:
            continue  # confirm 被试到此为止：不打开
        try:
            record = confirm.load_erpcore_p3_subject(root, subject)
        except (ValueError, FileNotFoundError) as exc:
            rows.append(
                _row(subject, "load_record", "FAIL", f"{type(exc).__name__}: {exc}")
            )
            continue
        rows.append(
            _row(
                subject,
                "load_record",
                "PASS",
                f"{len(record.ch_names)} channels, {len(record.stimulus_times)} stimuli, {len(record.response_times)} responses",
            )
        )
        rows.extend(_signal_checks(record))
    rows.extend(_scan_official_scripts(scripts_dir))
    rows.extend(_exclusion_rows(exclusions))
    return rows


def render_markdown(rows: list[dict], root: Path) -> str:
    n_fail = sum(row["status"] == "FAIL" for row in rows)
    lines = [
        f"# ERP CORE P3 机械 I/O 检查（{root}）",
        "",
        f"总判定：**{'PASS' if n_fail == 0 else f'FAIL ({n_fail} 项)'}**  —— 本表不含任何效应量或结局。",
        "",
        "| subject | check | status | detail |",
        "|---|---|---|---|",
    ]
    for row in rows:
        detail = row["detail"].replace("|", "\\|")
        lines.append(
            f"| {row['subject']} | {row['check']} | {row['status']} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(rows: list[dict], root: Path, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "io_check_report.md").write_text(
        render_markdown(rows, root), encoding="utf-8"
    )
    (out_dir / "io_check_report.json").write_text(
        json.dumps(
            {
                "root": str(root),
                "rows": rows,
                "all_pass": all(row["status"] != "FAIL" for row in rows),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return all(row["status"] != "FAIL" for row in rows)


def _break_subject(
    root: Path, subject: int, *, flip_veog: bool, drop_channel: str | None
) -> None:
    """自测用：翻转 VEOG_lower 极性 和/或 删掉一个必需通道，制造必须被抓住的缺陷。"""
    import mne
    from mne.export import export_raw

    path = confirm.discover_subject_file(root, subject)
    raw = confirm.read_raw_erpcore(path)
    data = raw.get_data()
    if flip_veog:
        data[raw.ch_names.index("VEOG_lower")] *= -1.0
    keep = [
        position for position, name in enumerate(raw.ch_names) if name != drop_channel
    ]
    info = mne.create_info(
        [raw.ch_names[position] for position in keep], raw.info["sfreq"], "eeg"
    )
    broken = mne.io.RawArray(data[keep], info, verbose="ERROR")
    broken.set_annotations(raw.annotations)
    export_raw(path, broken, fmt="brainvision", overwrite=True, verbose="ERROR")


def selftest(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir / "synthetic_data"
    subjects = IO_ONLY_SUBJECTS + confirm.SELFTEST_CONFIRM_SUBJECTS
    # 001–005 按真实规模（200 试次）生成，检查阈值与真实运行完全相同；confirm 被试永不打开，给 20 试次即可
    trials = {s: (200 if s in IO_ONLY_SUBJECTS else 20) for s in subjects}
    confirm.make_synthetic_p3_dataset(
        root,
        trials,
        seed=confirm.EVENT_SEEDS[1],
        events_tsv_for={s for s in subjects if s % 2 == 1},
    )
    polarity_subject, channel_subject = 3, 4
    _break_subject(root, polarity_subject, flip_veog=True, drop_channel=None)
    _break_subject(root, channel_subject, flip_veog=False, drop_channel="HEOG_right")
    exclusions = out_dir / "official_exclusions.json"
    exclusions.write_text(
        json.dumps(
            {
                "paradigm": "P3",
                "source_file": "synthetic",
                "source_sha256": None,
                "excluded_subjects": [13],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = run_check(root, subjects=subjects, scripts_dir=None, exclusions=exclusions)
    write_reports(rows, root, out_dir)
    manifest = confirm.write_data_manifest(
        root,
        subjects,
        out_dir / "data_manifest.json",
        source="synthetic (selftest)",
        version="n/a",
        license_text="n/a",
        download_date="n/a",
    )

    def fails(subject: int) -> set[str]:
        tag = f"sub-{subject:03d}"
        return {
            row["check"]
            for row in rows
            if row["subject"] == tag and row["status"] == "FAIL"
        }

    broken = {polarity_subject, channel_subject}
    other_fail = [
        row
        for row in rows
        if row["status"] == "FAIL"
        and row["subject"] not in {f"sub-{s:03d}" for s in broken}
    ]
    n_rule = [row for row in rows if row["check"] == "confirm_n_ge_30"]
    checks = {
        "polarity_flip_caught_and_only_that": fails(polarity_subject)
        == {"veog_blink_polarity"},
        "missing_channel_caught_at_load": fails(channel_subject) == {"load_record"},
        "other_subjects_all_pass": not other_fail,
        "confirm_subjects_never_opened": not any(
            row["subject"] == f"sub-{s:03d}" and row["check"] == "load_record"
            for s in confirm.SELFTEST_CONFIRM_SUBJECTS
            for row in rows
        ),
        "io_subjects_opened": all(
            any(
                row["subject"] == f"sub-{s:03d}" and row["check"] == "load_record"
                for row in rows
            )
            for s in IO_ONLY_SUBJECTS
        ),
        "manifest_lists_all_files": manifest["n_files"] >= 3 * len(subjects),
        # 排除清单只排 sub-013 ⇒ 规划 35 − 1 = 34 ≥ 30：规则按清单算，不看文件是否在场
        "confirm_n_rule_from_exclusion_list": len(n_rule) == 1
        and n_rule[0]["status"] == "PASS"
        and "confirm N = 34" in n_rule[0]["detail"],
    }
    report = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "polarity_subject_fail_checks": sorted(fails(polarity_subject)),
        "channel_subject_fail_checks": sorted(fails(channel_subject)),
        "n_rows": len(rows),
    }
    (out_dir / "selftest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path, help="Report output directory")
    parser.add_argument(
        "--scripts-dir",
        type=Path,
        help="Path to the official processing scripts",
    )
    parser.add_argument("--official-exclusions", type=Path)
    parser.add_argument(
        "--write-manifest", type=Path, help="Write the input checksum manifest to this path"
    )
    parser.add_argument("--source", default="[FILL: OSF etdkz folder name + URL]")
    parser.add_argument("--version", default="[FILL: OSF version / date]")
    parser.add_argument(
        "--license",
        default="[FILL: LICENSE file in download; erpinfo.org states CC BY-SA 4.0]",
    )
    parser.add_argument("--download-date", default="[FILL]")
    parser.add_argument("--selftest", type=Path)
    args = parser.parse_args()
    if args.selftest is not None:
        report = selftest(args.selftest)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report["all_pass"] else 1
    if args.data_root is None or args.out is None:
        parser.error("--data-root and --out are required")
    rows = run_check(
        args.data_root,
        subjects=ALL_SUBJECTS,
        scripts_dir=args.scripts_dir,
        exclusions=args.official_exclusions,
    )
    ok = write_reports(rows, args.data_root, args.out)
    if args.write_manifest is not None:
        confirm.write_data_manifest(
            args.data_root,
            ALL_SUBJECTS,
            args.write_manifest,
            source=args.source,
            version=args.version,
            license_text=args.license,
            download_date=args.download_date,
        )
    print(render_markdown(rows, args.data_root))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
