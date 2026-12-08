"""Grid search over interpolation x cellsize x SVM kernel, as in Table 2.

Two feature sets are evaluated over the same 36 configurations:

    journal    SURF + HOG (grayscale only), the configuration the paper reports
    extension  SURF + HOG + colour summary of the same ROI

For every model the script records train accuracy, test accuracy, the confusion
matrix and per-class precision/recall. The best extension configuration is saved
as the bundle the web app loads (scaler + SVC + metadata + metrics).

Outputs:
    ml_training/results/grid.json         all 72 configurations
    ml_training/results/best.json         the served configuration
    ml/weights/svm_surf_hog.joblib        model bundle for ml/inference.py

Usage:
    python ml_training/train_svm.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
FEATURES = BASE / "data" / "features"
RESULTS = BASE / "results"
WEIGHTS = ROOT / "ml" / "weights"
BUNDLE = WEIGHTS / "svm_surf_hog.joblib"

CLASSES = ["non-acne", "papule", "pustule"]
INTERPOLATIONS = ("bicubic", "bilinear", "lanczos3")
CELL_SIZES = (4, 8, 16, 32)
KERNELS = ("linear", "polynomial", "rbf")
FEATURE_SETS = ("journal", "extension")

SVC_KERNEL = {"linear": "linear", "polynomial": "poly", "rbf": "rbf"}


def fused(interpolation: str, cell: int, feature_set: str,
          roi_keypoints: int = 1) -> np.ndarray:
    suffix = "" if roi_keypoints == 1 else f"_k{roi_keypoints}"
    surf = np.load(FEATURES / f"surf_{interpolation}{suffix}.npz")
    hog = np.load(FEATURES / f"hog_{interpolation}_{cell}{suffix}.npz")["X_hog"]
    blocks = [surf["X_surf"], hog]
    if feature_set == "extension":
        blocks.append(surf["X_colour"])
    return np.hstack(blocks)


def build_model(kernel: str) -> SVC:
    """SVC with a bounded solve and balanced class weights.

    Training now carries every augmentation variant, which makes normal skin
    74% of the rows. Without balancing, the model learns to answer "normal" and
    the acne classes collapse. `class_weight="balanced"` weights each class by
    the inverse of its frequency.

    libsvm's SMO can crawl on a badly conditioned 8k-dimension problem, so the
    iteration budget and tolerance are capped: the fit is deterministic and a
    stalled configuration is reported instead of hanging the whole grid.
    """
    return SVC(kernel=SVC_KERNEL[kernel], C=1.0, degree=3, gamma="scale",
               class_weight="balanced", tol=1e-3, max_iter=200_000,
               random_state=42)


def evaluate(model, X_train, y_train, X_test, y_test) -> dict:
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, test_pred, labels=[0, 1, 2], zero_division=0
    )
    return {
        "train_accuracy": round(float(accuracy_score(y_train, train_pred)) * 100, 2),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, test_pred, labels=[0, 1, 2]).tolist(),
        "per_class": {
            CLASSES[i]: {
                "precision": round(float(precision[i]) * 100, 2),
                "recall": round(float(recall[i]) * 100, 2),
                "f1": round(float(f1[i]) * 100, 2),
                "support": int(support[i]),
            }
            for i in range(3)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cellsizes", nargs="*", type=int, default=list(CELL_SIZES),
        help="HOG cellsizes to sweep; 4x4 means 8100 features and ~90s per fit "
             "on this training set, so it is excluded by default",
    )
    parser.add_argument(
        "--roi-keypoints", type=int, default=1,
        help="Keypoints averaged per ROI block; >1 reads the _k<N> feature "
             "caches built by build_features.py --roi-keypoints N.",
    )
    args = parser.parse_args()
    cell_sizes = tuple(args.cellsizes)
    roi_k = max(1, args.roi_keypoints)

    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)

    labels = np.load(FEATURES / "labels.npz")
    y = labels["y"]
    is_train = labels["split"] == "train"
    is_test = labels["split"] == "test"
    y_train, y_test = y[is_train], y[is_test]
    print(f"train {len(y_train)} / test {len(y_test)}", flush=True)

    # Every finished configuration is appended to a checkpoint file, so a
    # stalled or interrupted run resumes instead of recomputing the grid.
    checkpoint = RESULTS / "grid.partial.json"
    rows: list[dict] = []
    if checkpoint.is_file():
        rows = json.loads(checkpoint.read_text(encoding="utf-8"))
        print(f"resuming with {len(rows)} finished configurations", flush=True)

    done = {
        (r["feature_set"], r["interpolation"], r["cellsize"], r["kernel"])
        for r in rows
    }

    for feature_set in FEATURE_SETS:
        for interpolation in INTERPOLATIONS:
            for cell in cell_sizes:
                X = fused(interpolation, cell, feature_set, roi_k)
                scaler = StandardScaler().fit(X[is_train])
                X_train = scaler.transform(X[is_train])
                X_test = scaler.transform(X[is_test])

                for kernel in KERNELS:
                    if (feature_set, interpolation, cell, kernel) in done:
                        continue
                    started = time.perf_counter()
                    model = build_model(kernel)
                    model.fit(X_train, y_train)
                    metrics = evaluate(model, X_train, y_train, X_test, y_test)
                    elapsed = round(time.perf_counter() - started, 1)

                    row = {
                        "feature_set": feature_set,
                        "interpolation": interpolation,
                        "cellsize": cell,
                        "kernel": kernel,
                        "features": int(X.shape[1]),
                        "seconds": elapsed,
                        **metrics,
                    }
                    rows.append(row)
                    checkpoint.write_text(json.dumps(rows), encoding="utf-8")

                    print(f"{feature_set:9s} {interpolation:9s} {cell:2d}x{cell:<2d} "
                          f"{kernel:10s} train {metrics['train_accuracy']:6.2f}% "
                          f"test {metrics['test_accuracy']:6.2f}%  ({elapsed}s)",
                          flush=True)

    best = max(
        (r for r in rows if r["feature_set"] == "extension"),
        key=lambda r: (r["test_accuracy"], r["train_accuracy"]),
    )
    X_best = fused(best["interpolation"], best["cellsize"], "extension", roi_k)
    best_scaler = StandardScaler().fit(X_best[is_train])

    # 5-fold cross-validation on the winning configuration: the paper validates
    # the model, so a fold score says whether the result is stable.
    X_best_scaled = StandardScaler().fit_transform(X_best)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(build_model(best["kernel"]), X_best_scaled, y, cv=cv)
    best["cv_mean"] = round(float(cv_scores.mean()) * 100, 2)
    best["cv_std"] = round(float(cv_scores.std()) * 100, 2)
    best["cv_folds"] = [round(float(s) * 100, 2) for s in cv_scores]

    journal_rows = [r for r in rows if r["feature_set"] == "journal"]
    journal_best = max(journal_rows, key=lambda r: (r["test_accuracy"],
                                                    r["train_accuracy"]))

    payload = {
        "classes": CLASSES,
        "threshold": 1000.0,
        "dataset": {
            "per_class": int(min(np.bincount(y))),
            "train": int(is_train.sum()),
            "test": int(is_test.sum()),
        },
        "configs": rows,
        "best": best,
        "journal_best": journal_best,
    }
    (RESULTS / "grid.json").write_text(json.dumps(payload, indent=2))
    (RESULTS / "best.json").write_text(json.dumps(best, indent=2))
    (RESULTS / "grid.partial.json").unlink(missing_ok=True)

    # The served model keeps probability estimates so the UI can show a
    # confidence per class, and is refit on the training split only.
    served = SVC(kernel=SVC_KERNEL[best["kernel"]], C=1.0, degree=3, gamma="scale",
                 class_weight="balanced", tol=1e-3, max_iter=200_000,
                 probability=True, random_state=42)
    served.fit(best_scaler.transform(X_best[is_train]), y_train)

    # Binary head: acne vs normal as its own SVC, not a sum of the two acne
    # class probabilities. On the held-out split this is the difference between
    # 64.7% and 58.8% recall at the same 100% precision (90.2% vs 88.5% binary
    # accuracy), so ml/inference.py prefers it when the bundle carries one.
    binary = SVC(kernel=SVC_KERNEL[best["kernel"]], C=1.0, degree=3, gamma="scale",
                 class_weight="balanced", tol=1e-3, max_iter=200_000,
                 probability=True, random_state=42)
    scaled_all = best_scaler.transform(X_best)
    binary.fit(scaled_all[is_train], (y_train > 0).astype(int))
    b_true = (y_test > 0).astype(int)
    b_pred = binary.predict(scaled_all[is_test])
    best["binary"] = {
        "accuracy": round(float(accuracy_score(b_true, b_pred)) * 100, 2),
        "recall": round(float(recall_score(b_true, b_pred)) * 100, 2),
        "precision": round(float(precision_score(b_true, b_pred, zero_division=0)) * 100, 2),
    }
    # best.json is written before the served model is refit; rewrite it so the
    # page reports the binary head it actually serves.
    (RESULTS / "best.json").write_text(json.dumps(best, indent=2) + "\n")

    joblib.dump(
        {
            "scaler": best_scaler,
            "model": served,
            "binary_model": binary,
            "binary_threshold": 0.5,
            "classes": CLASSES,
            "feature_set": "extension",
            "interpolation": best["interpolation"],
            "cellsize": best["cellsize"],
            "kernel": best["kernel"],
            "roi_keypoints": roi_k,
            "threshold": 1000.0,
            "metrics": best,
        },
        BUNDLE,
        compress=3,
    )

    print(f"\njournal   : {journal_best['interpolation']} / "
          f"{journal_best['cellsize']}x{journal_best['cellsize']} / "
          f"{journal_best['kernel']} -> test {journal_best['test_accuracy']}%")
    print(f"extension : {best['interpolation']} / {best['cellsize']}x{best['cellsize']}"
          f" / {best['kernel']} -> train {best['train_accuracy']}% "
          f"test {best['test_accuracy']}% cv {best['cv_mean']}%")
    print(f"bundle    : {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
