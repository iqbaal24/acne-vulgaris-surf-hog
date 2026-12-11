"""Statistical figures for the written report (matplotlib, PNG).

The web app draws its charts as inline SVG so the pages stay dependency-free;
the report needs the same numbers as printed figures instead. This script is
that second renderer: it reads the artifacts the training run already produced
(``ml_training/results/*.json``) and writes PNGs into ``docs/figures/``.

    python ml_training/make_figures.py

Figures
-------
01  accuracy vs HOG cell size, one panel per feature set, one line per kernel
02  per-image feature profile (photo beside the colour-feature values)
03  train vs test accuracy, every grid configuration
04  per-fold cross-validation accuracy

Matplotlib is a documentation-only dependency: it is not imported by the web
app, and it is not in ``requirements.txt`` because the deploy image has no use
for it. Install it with ``requirements-docs.txt`` before running this.

Numbers here must agree with the pages: both read the same JSON, so a change to
a training run moves the report and the site together.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "ml_training" / "results"
RAW = ROOT / "ml_training" / "data" / "raw"
OUT = ROOT / "docs" / "figures"

# Palette: matplotlib's default blue for data, muted grays for structure, and
# pastel spans for the feature groups (the look the report template uses).
DATA_BLUE = "#1f77b4"
DATA_ORANGE = "#e8871a"
DATA_PURPLE = "#4f46e5"
GRID = "#cccccc"
INK = "#222222"
SOFT = "#555555"

KERNEL_COLORS = {
    "linear": DATA_BLUE,
    "polynomial": DATA_ORANGE,
    "rbf": DATA_PURPLE,
}
KERNEL_LABELS = {"linear": "Linear", "polynomial": "Polynomial", "rbf": "RBF"}

# Colour-vector layout, in the exact order ml.features.colour_vector() emits.
# Groups are contiguous so each one can be drawn as a single span.
COLOUR_FEATURES = [
    "Red mean",
    "Red std",
    "Red p95",
    "Core share",
    "Core/halo",
    "Bright peak",
    "Sat p10",
    "Sat mean",
    "Value mean",
    "Value std",
]
COLOUR_GROUPS = [
    ("Redness", 0, 3, "#f7d5d5"),
    ("Purulent core", 3, 5, "#f6e3c9"),
    ("Brightness", 5, 6, "#d9e7f7"),
    ("Saturation", 6, 8, "#d7ecdb"),
    ("Luminance", 8, 10, "#e6ddf2"),
]

SAMPLE_CLASSES = [
    ("normal_skin", "Non-acne"),
    ("papule", "Papule"),
    ("pustule", "Pustule"),
]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": "#888888",
            "axes.labelcolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.is_file():
        print(f"  skip: {path.name} not found (run the training scripts first)")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")
    return path


def _series_by_cellsize(grid: dict, feature_set: str, kernel: str) -> list[dict]:
    """Mean / min / max test accuracy per cell size, across the interpolations."""
    rows = [
        row
        for row in grid["configs"]
        if row.get("feature_set") == feature_set and row.get("kernel") == kernel
    ]
    cellsizes = sorted({int(row["cellsize"]) for row in rows})
    out = []
    for cellsize in cellsizes:
        values = [
            float(row["test_accuracy"])
            for row in rows
            if int(row["cellsize"]) == cellsize and row.get("test_accuracy") is not None
        ]
        if not values:
            continue
        out.append(
            {
                "cellsize": cellsize,
                "mean": float(np.mean(values)),
                "lo": float(np.min(values)),
                "hi": float(np.max(values)),
                "runs": len(values),
            }
        )
    return out


def figure_accuracy_curve(grid: dict) -> None:
    """Accuracy against HOG cell size: the parameter sweep's main trend."""
    sets = [("journal", "SURF + HOG (fitur jurnal)"), ("extension", "SURF + HOG + warna")]
    available = [
        (key, title)
        for key, title in sets
        if any(row.get("feature_set") == key for row in grid["configs"])
    ]
    if not available:
        return

    # Shared y-range: the panels are read side by side, so a steeper slope has
    # to mean a bigger change rather than a tighter axis.
    everything = [
        point["mean"]
        for key, _ in available
        for kernel in KERNEL_COLORS
        for point in _series_by_cellsize(grid, key, kernel)
    ]
    span = max(max(everything) - min(everything), 1.0)
    y_min = max(0.0, np.floor((min(everything) - 0.15 * span) / 5.0) * 5.0)
    y_max = min(100.0, np.ceil((max(everything) + 0.15 * span) / 5.0) * 5.0)

    fig, axes = plt.subplots(
        1, len(available), figsize=(11.2, 3.6), sharey=True, squeeze=False
    )
    axes = axes[0]

    # Value labels are offset per kernel: when the lines converge (16x16 and
    # 32x32 do), three labels at one x collide unless each sits at its own
    # height offset.
    label_offsets = {"linear": (0, -14), "polynomial": (0, 8), "rbf": (0, 15)}

    for ax, (key, title) in zip(axes, available):
        for kernel, color in KERNEL_COLORS.items():
            points = _series_by_cellsize(grid, key, kernel)
            if len(points) < 2:
                continue
            xs = [point["cellsize"] for point in points]
            ys = [point["mean"] for point in points]
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=5,
                linewidth=1.8,
                color=color,
                label=KERNEL_LABELS[kernel],
                zorder=3,
            )
            for point in points:
                ax.annotate(
                    f"{point['mean']:.1f}",
                    (point["cellsize"], point["mean"]),
                    textcoords="offset points",
                    xytext=label_offsets[kernel],
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color=color,
                    zorder=4,
                )

        best = max(
            (
                (point["mean"], point["cellsize"], kernel)
                for kernel, _ in KERNEL_COLORS.items()
                for point in _series_by_cellsize(grid, key, kernel)
            ),
            default=None,
        )
        if best:
            mean, cellsize, kernel = best
            # The winning point is ringed, and the caption goes in the corner:
            # an in-plot callout near the point sat on top of the lines.
            ax.plot(
                [cellsize],
                [mean],
                marker="o",
                markersize=12,
                markerfacecolor="none",
                markeredgecolor=INK,
                markeredgewidth=1.2,
                linestyle="none",
                zorder=5,
            )
            ax.text(
                0.03,
                0.05,
                f"terbaik: {KERNEL_LABELS[kernel]} {cellsize}\u00d7{cellsize} \u2014 {mean:.2f}%",
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=7.5,
                fontweight="bold",
                color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#bbbbbb", lw=0.7),
            )

        ax.set_title(title)
        ax.set_xlabel("Ukuran sel HOG (piksel)")
        ax.set_xticks(sorted({int(row["cellsize"]) for row in grid["configs"]}))
        ax.set_xticklabels(
            [f"{c}\u00d7{c}" for c in sorted({int(row["cellsize"]) for row in grid["configs"]})]
        )
        ax.set_ylim(y_min, y_max)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Akurasi uji (%)")
    # One legend for both panels, under the figure: it was on the right panel
    # only, which left the left panel's colours unexplained.
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        "Akurasi uji terhadap ukuran sel HOG, per kernel SVM",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig01_akurasi_cellsize.png")


def _representative_image(class_dir: str, probe: int = 25) -> Path | None:
    """The class's most typical photo: the one whose mean redness is median.

    Picking the alphabetically first file put an unusually yellow normal-skin
    photo in the figure, which reads as a bug in the feature vector rather than
    as one odd sample. Sampling a handful and taking the median-redness one
    keeps the row honest and keeps the figure identical across runs.
    """
    folder = RAW / class_dir
    if not folder.is_dir():
        return None
    candidates: list[Path] = []
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        candidates.extend(sorted(folder.rglob(pattern)))
    if not candidates:
        return None

    scored = []
    for path in candidates[:probe]:
        try:
            with Image.open(path) as source:
                rgb = np.asarray(source.convert("RGB").resize((128, 128)), dtype=np.float64)
        except OSError:
            continue
        scored.append((float((rgb[..., 0] - rgb[..., 1]).mean()), path))
    if not scored:
        return candidates[0]

    median = float(np.median([score for score, _ in scored]))
    return min(scored, key=lambda item: abs(item[0] - median))[1]


def figure_feature_profile() -> None:
    """One row per class: the photo, and its colour-feature vector beside it.

    A whole-image classifier is hard to argue about from one accuracy number, so
    this shows what the model actually receives: ten colour measurements per
    photo, grouped by what they describe. The two acne classes separate on the
    core/brightness group, which is the extension the paper adds.
    """
    sys.path.insert(0, str(ROOT))
    from ml import features

    samples = []
    for class_dir, label in SAMPLE_CLASSES:
        path = _representative_image(class_dir)
        if path is None:
            continue
        try:
            data = features.extract(path, interpolation="bilinear", cell_size=16)
        except (OSError, ValueError):
            continue
        samples.append((label, path, data, features))

    if not samples:
        print("  skip: no sample photos under ml_training/data/raw")
        return

    fig, axes = plt.subplots(
        len(samples),
        2,
        figsize=(12.4, 3.0 * len(samples)),
        gridspec_kw={"width_ratios": [1.0, 2.6]},
        squeeze=False,
    )

    xs = np.arange(len(COLOUR_FEATURES))

    # One y-range for every row: three profiles on three different scales cannot
    # be compared, and comparing them is the point of the figure.
    all_values = np.concatenate(
        [np.asarray(data["colour"], dtype=float) for _, _, data, _ in samples]
    )
    pad = 0.12 * max(all_values.max() - all_values.min(), 1e-6)
    y_limits = (all_values.min() - pad, all_values.max() + pad * 2.2)

    for row, (label, path, data, _module) in enumerate(samples):
        # Left: the photo the numbers came from.
        photo_ax, plot_ax = axes[row]
        with Image.open(path) as source:
            photo_ax.imshow(source.convert("RGB").resize((256, 256)))
        photo_ax.set_title(f"Citra: {path.name[:28]}", fontsize=8.5)
        photo_ax.set_xticks([])
        photo_ax.set_yticks([])
        photo_ax.grid(False)
        for spine in photo_ax.spines.values():
            spine.set_visible(False)

        values = np.asarray(data["colour"], dtype=float)

        # Coloured spans per feature group, labels at the top of each span.
        for name, start, stop, color in COLOUR_GROUPS:
            if start >= len(values):
                continue
            plot_ax.axvspan(start - 0.5, min(stop, len(values)) - 0.5, color=color, zorder=0)
            plot_ax.text(
                (start + min(stop, len(values))) / 2 - 0.5,
                0.985,
                name,
                transform=plot_ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7,
                color="#777777",
            )

        plot_ax.plot(xs, values, marker="o", markersize=4.5, linewidth=1.4, color=DATA_BLUE, zorder=3)
        for x, value in zip(xs, values):
            plot_ax.annotate(
                f"{value:.3g}",
                (x, value),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=6.2,
                color=DATA_BLUE,
            )

        # The stats box the reference figure carries: what the vector cannot show.
        # Bottom-left, not top-right: the top-right corner holds the last group's
        # label, and the tallest point in these rows sits near the top too.
        summary = (
            f"keypoint SURF: {data['keypoints']}\n"
            f"dimensi fitur: {len(data['features_full'])}\n"
            f"kelas: {label}"
        )
        plot_ax.text(
            0.015,
            0.03,
            summary,
            transform=plot_ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=6.6,
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.32", fc="#ffffff", ec="#cccccc", lw=0.6),
            zorder=4,
        )

        plot_ax.set_title(f"Nilai Setiap Fitur \u2014 {label}", fontsize=9)
        plot_ax.set_xticks(xs)
        plot_ax.set_xticklabels(COLOUR_FEATURES, rotation=38, ha="right", fontsize=6.8)
        plot_ax.set_ylabel("Nilai")
        plot_ax.set_ylim(*y_limits)
        plot_ax.set_axisbelow(True)
        plot_ax.margins(x=0.02)
        plot_ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save(fig, "fig02_profil_fitur.png")


def figure_train_test_scatter(grid: dict) -> None:
    """Every configuration as train-vs-test accuracy: the overfitting picture."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))

    handles = []
    for kernel, color in KERNEL_COLORS.items():
        rows = [
            row
            for row in grid["configs"]
            if row.get("kernel") == kernel
            and row.get("train_accuracy") is not None
            and row.get("test_accuracy") is not None
        ]
        if not rows:
            continue
        for feature_set in sorted({row.get("feature_set") for row in rows}):
            subset = [row for row in rows if row.get("feature_set") == feature_set]
            ax.scatter(
                [row["train_accuracy"] for row in subset],
                [row["test_accuracy"] for row in subset],
                s=34,
                marker="o" if feature_set == "journal" else "s",
                facecolor=color if feature_set == "journal" else "white",
                edgecolor=color,
                linewidth=1.1,
                alpha=0.9,
                zorder=3,
            )
        handles.append(
            Patch(facecolor=color, edgecolor=color, label=KERNEL_LABELS[kernel])
        )

    handles += [
        plt.Line2D([], [], marker="o", linestyle="", color="#888888", label="Fitur jurnal"),
        plt.Line2D([], [], marker="s", linestyle="", markerfacecolor="white",
                   markeredgecolor="#888888", label="Fitur + warna"),
    ]

    best = grid.get("best")
    if best:
        ax.annotate(
            f"terbaik {best['test_accuracy']:.2f}%",
            (best["train_accuracy"], best["test_accuracy"]),
            textcoords="offset points",
            xytext=(-14, 14),
            ha="right",
            fontsize=8,
            fontweight="bold",
            color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.7, color="#999999"),
        )

    # Train accuracy clusters near 100 while test accuracy spans 45-87, so an
    # axis that starts at 0 spends most of its width on empty space and squeezes
    # the cluster. Fit the axes to the data instead.
    trains = [row["train_accuracy"] for row in grid["configs"] if row.get("train_accuracy") is not None]
    tests = [row["test_accuracy"] for row in grid["configs"] if row.get("test_accuracy") is not None]
    if trains and tests:
        ax.set_xlim(min(trains) - 2.5, 101.0)
        ax.set_ylim(min(tests) - 3.0, max(tests) + 5.0)

    ax.set_xlabel("Akurasi data latih (%)")
    ax.set_ylabel("Akurasi data uji (%)")
    ax.set_title(f"Sebaran akurasi latih vs uji \u2014 {len(grid['configs'])} konfigurasi")
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="lower left",
        title="warna = kernel \u00b7 bentuk = set fitur",
        title_fontsize=7.5,
        alignment="left",
    )
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig03_sebaran_latih_uji.png")


def figure_cv_folds(best: dict) -> None:
    """Per-fold accuracy with the mean and the +/- 1 SD band."""
    folds = best.get("cv_folds") or []
    if len(folds) < 2:
        print("  skip: best.json has no cv_folds")
        return
    folds = [float(value) for value in folds]
    mean = float(best.get("cv_mean", np.mean(folds)))
    std = float(best.get("cv_std", np.std(folds, ddof=1)))

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = np.arange(1, len(folds) + 1)

    ax.axhspan(mean - std, mean + std, color="#dcebe4", zorder=0, label="\u00b11 simpangan baku")
    ax.axhline(mean, color=INK, linestyle="--", linewidth=1.2, zorder=2)
    ax.plot(xs, folds, marker="o", markersize=6, linewidth=1.6, color=DATA_BLUE, zorder=3)

    for x, value in zip(xs, folds):
        ax.annotate(
            f"{value:.2f}",
            (x, value),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=7.5,
            color=DATA_BLUE,
        )

    ax.text(
        xs[0],
        mean,
        f"  rata-rata {mean:.2f}%",
        va="bottom",
        ha="left",
        fontsize=8,
        color=INK,
        fontweight="bold",
        # White backing: without it the dashed mean line runs through the text.
        bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="none", alpha=0.9),
        zorder=5,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Fold {x}" for x in xs])
    ax.set_xlim(0.4, len(folds) + 0.6)
    ax.set_ylabel("Akurasi (%)")
    ax.set_title(f"Akurasi per fold cross-validation (5 fold)")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "fig04_cv_folds.png")


def main() -> int:
    _style()
    print(f"figures -> {OUT.relative_to(ROOT)}")

    grid = _load("grid.json")
    best = _load("best.json")

    if grid:
        figure_accuracy_curve(grid)
        figure_train_test_scatter(grid)
    if best:
        figure_cv_folds(best)
    figure_feature_profile()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
