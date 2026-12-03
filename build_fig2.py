#!/usr/bin/env python3
"""Render the submitted three-panel contrast figure from archived estimands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

from src.thresholds import value

W = Path(__file__).resolve().parent
SRC = W
OUT = W / "figures"
QA = OUT / "qa"
GEOM = W / "experiments/EXP001-geometry/runs/r0003/metrics.json"
EXPA = W / "experiments/EXPA01-erp-eye-strata/runs/r0001/metrics.json"
EXPB = W / "experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json"

INK, MID, SOFT, BAND = "#1A1A1A", "#888888", "#aaaaaa", "#E1E1E1"
FS = 9.0
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "eyebci-fig2-20260917",
        "axes.unicode_minus": True,
    }
)

MINUS = "−"


def signed(value: float, digits: int) -> str:
    text = f"{abs(value):.{digits}f}"
    return (MINUS if value < 0 else "+") + text


def bare_axes(ax) -> None:
    """One bottom rule only, matching the archived panel style."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=3, width=0.8, pad=3)


def point_row(ax, y: float, mean: float, ci, *, size: float = 3.6) -> None:
    ax.plot(ci, [y, y], color=INK, lw=1.0, solid_capstyle="butt", zorder=3)
    ax.plot([mean], [y], "o", color=INK, ms=size, zorder=4)


def panel_a(ax, geom: dict) -> None:
    archived = json.loads((SRC / "figure_data/plot_data.json").read_text())["contrasts"]
    whitened = geom["comparisons"]["auroc_excess"]["contrasts"][
        "random_R_minus_uniform"
    ]
    rows = [
        (
            "Supervised",
            archived["independent_eog"]["mean"],
            archived["independent_eog"]["ci"],
        ),
        ("Fp1-derived", archived["fp1_derived"]["mean"], archived["fp1_derived"]["ci"]),
        ("Guarded", archived["guarded"]["mean"], archived["guarded"]["ci"]),
        ("Raw", archived["raw"]["mean"], archived["raw"]["ci"]),
        ("Circular", archived["circular"]["mean"], archived["circular"]["ci"]),
        ("Whitened random", whitened["mean"], whitened["ci95"]),
        (
            "Random rank",
            archived["random_rank6"]["mean"],
            archived["random_rank6"]["ci"],
        ),
    ]

    ax.axvspan(-value("equivalence_band"), value("equivalence_band"), color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MID, lw=0.8, zorder=1)
    # 数值列移到轴框外右侧，与误差线不再共用一段量程
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for index, (name, mean, ci) in enumerate(rows):
        point_row(ax, index, mean, ci)
        ax.text(
            1.36,
            index,
            signed(mean, 4),
            ha="right",
            va="center",
            fontsize=FS,
            transform=trans,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _, _ in rows])
    ax.set_ylim(len(rows) - 0.40, -0.90)
    ax.set_xlim(-0.165, 0.163)
    ax.set_xticks([-0.15, 0, 0.15])
    ax.text(
        0.55, 1.02, f'±{value("equivalence_band"):.2f}', ha="center", va="bottom", fontsize=FS, color=MID, transform=ax.transAxes
    )
    ax.set_xlabel("arm minus uniform", labelpad=2)
    bare_axes(ax)


def panel_b(ax, geom: dict) -> None:
    subjects = [s["subject"] for s in geom["subjects"]]
    probe = geom["comparisons"]["auroc_excess"]["contrasts"][
        "random_R_minus_random_rank6"
    ]
    energy = geom["comparisons"]["aligned"]["contrasts"]["random_R_minus_random_rank6"]
    x = np.array(probe["per_subject"])
    y = np.array(energy["per_subject"])
    ax.axvline(0, color=MID, lw=0.8, zorder=1)
    ax.axhline(0, color=MID, lw=0.8, zorder=1)
    ax.plot(x, y, "o", color=MID, ms=3.1, mfc="white", mew=1.0, zorder=3)
    ax.plot([probe["mean"]], [energy["mean"]], "D", color=INK, ms=4.2, zorder=5)
    outlier = int(np.argmax(y))
    ax.annotate(
        subjects[outlier],
        (x[outlier], y[outlier]),
        textcoords="offset points",
        xytext=(-6, -3),
        ha="right",
        fontsize=FS,
        color=INK,
    )
    ax.set_xlim(-0.165, 0.055)
    ax.set_ylim(-0.12, 1.45)
    ax.set_xticks([-0.15, -0.05, 0.05])
    ax.set_yticks([0, 0.5, 1.0])

    ax.text(
        0.03,
        0.72,
        f"probe {signed(probe['mean'], 3)}",
        ha="left",
        va="top",
        fontsize=FS,
        transform=ax.transAxes,
    )
    ax.text(
        0.03,
        0.57,
        f"energy {signed(energy['mean'], 3)}",
        ha="left",
        va="top",
        fontsize=FS,
        transform=ax.transAxes,
    )
    ax.set_xlabel("probe difference", labelpad=2)
    ax.set_ylabel("energy difference", labelpad=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_linewidth(0.8)
    ax.tick_params(length=3, width=0.8, pad=3)


def panel_c(ax, expa: dict, expb: dict) -> None:
    rows = [
        ("LS-EOG", expa, "eog_regression"),
        ("Supervised", expa, "independent_eog"),
        ("ICA+ICLabel", expb, "ica_iclabel_eye"),
        ("Circular", expa, "circular"),
        ("Uniform", expa, "uniform"),
        ("Guarded", expa, "guarded"),
        ("Random rank", expa, "random_rank"),
    ]
    margin = value("erp_retention_uv")
    # 两条参照线只画到数据行之上，顶行留给标记说明与 margin 标签
    ax.plot([0, 0], [-0.62, 6.45], color=MID, lw=0.8, zorder=1)
    ax.plot([-margin, -margin], [-0.62, 6.45], color=MID, lw=0.9,
            ls=(0, (4, 1.5, 1, 1.5)), zorder=1)
    for index, (name, source, arm) in enumerate(rows):
        free = source["within_stratum_cleaned_minus_raw"]["eye_free"][arm]["mean"]
        event = source["within_stratum_cleaned_minus_raw"]["eye_event"][arm]["mean"]
        ax.plot([free, event], [index, index], color=SOFT, lw=0.8, zorder=2)
        ax.plot([free], [index], "o", color=INK, ms=3.6, mfc="white", mew=0.8, zorder=4)
        ax.plot([event], [index], "o", color=INK, ms=3.6, zorder=4)
    # anchor the printed value to the row it belongs to, not to fixed coordinates
    supervised_row = next(
        i for i, (_, _, arm) in enumerate(rows) if arm == "independent_eog"
    )
    supervised = expa["between_stratum_paired"]["independent_eog"]
    ax.annotate(
        f"{signed(supervised['mean'], 2)}",
        (2.15, supervised_row),
        textcoords="offset points",
        xytext=(0, 0),
        ha="right",
        va="center",
        fontsize=FS,
        color=INK,
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _, _ in rows])
    ax.set_ylim(len(rows) - 0.40, -0.90)
    ax.set_xlim(-1.75, 2.20)
    ax.set_xticks([-1.5, -0.5, 0.5])
    ax.text(
        -margin - 0.08,
        -0.85,
        "margin",
        ha="right",
        va="bottom",
        fontsize=FS,
        color=MID,
    )
    # 标记含义放进面板顶行的空白区（右上，x > 0.3 处无数据），不再与面板标题同一行
    key_y = -0.85
    ax.plot([-0.46], [key_y], "o", color=INK, ms=3.6, mfc="white", mew=0.8, zorder=4,
            clip_on=False)
    ax.text(-0.24, key_y, "free", ha="left", va="center", fontsize=FS)
    ax.plot([0.70], [key_y], "o", color=INK, ms=3.6, zorder=4, clip_on=False)
    ax.text(0.91, key_y, "event", ha="left", va="center", fontsize=FS)
    ax.set_xlabel("cleaned minus raw, µV", labelpad=2)
    bare_axes(ax)


def main() -> None:
    geom = json.loads(GEOM.read_text())
    expa = json.loads(EXPA.read_text())
    expb = json.loads(EXPB.read_text())
    fig = plt.figure(figsize=(504 / 72, 148 / 72))
    axes = [
        fig.add_axes([0.170, 0.225, 0.180, 0.625]),
        fig.add_axes([0.510, 0.225, 0.155, 0.625]),
        fig.add_axes([0.830, 0.225, 0.155, 0.625]),
    ]
    panel_a(axes[0], geom)
    panel_b(axes[1], geom)
    panel_c(axes[2], expa, expb)
    for ax, title in zip(
        axes, ["(a) Probe excess", "(b) Two endpoints", "(c) Pz retention"]
    ):
        ax.text(
            0.0,
            1.17,
            title,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=FS,
            fontweight="normal",
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipped, sizes = [], set()
    for obj in fig.findobj(matplotlib.text.Text):
        if not obj.get_visible() or not obj.get_text():
            continue
        sizes.add(round(obj.get_fontsize(), 2))
        box = obj.get_window_extent(renderer)
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > fig.bbox.x1 + 0.5
            or box.y1 > fig.bbox.y1 + 0.5
        ):
            clipped.append(obj.get_text())
    if clipped:
        raise ValueError(f"clipped labels: {clipped}")
    if min(sizes) < 9.0:
        raise ValueError(f"font sizes below 9 pt: {sorted(sizes)}")
    OUT.mkdir(parents=True, exist_ok=True)
    QA.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"F1_arm_contrasts.{ext}", facecolor="white", dpi=300)
    (QA / "F1_arm_contrasts.json").write_text(
        json.dumps(
            {
                "size_bp": (fig.get_size_inches() * 72).tolist(),
                "font_sizes_pt": sorted(sizes),
                "clipped_text": clipped,
                "panels": 3,
                "hues": 0,
                "legend_boxes": 0,
                "inputs": {"geometry": GEOM.relative_to(W).as_posix(), "erp_strata": EXPA.relative_to(W).as_posix(), "erp_ica": EXPB.relative_to(W).as_posix()},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plt.close(fig)
    print("wrote", OUT / "F1_arm_contrasts.pdf", "sizes", sorted(sizes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the Figure 2 contrasts.")
    parser.add_argument("--out", type=Path, default=OUT)
    OUT = parser.parse_args().out
    QA = OUT / "qa"
    main()
