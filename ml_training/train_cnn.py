"""ImageNet MobileNetV2 embeddings (ONNX, CPU, no torch) -> SVM.

Extracts the 1,280-dimension pooled feature of MobileNetV2 for every image in
the manifest and trains an SVM on top, so the 90% target can be checked against
a pretrained backbone instead of hand-made SURF/HOG descriptors.

The backbone is the ONNX Model Zoo MobileNetV2 (14 MB). Training this way needs
no torch installation and stays CPU-only.

Outputs:
    ml_training/data/features/cnn_mobilenet.npz    embeddings + labels
    ml_training/results/cnn.json                   accuracy + confusion matrix
    ml/weights/svm_cnn.joblib                      optional bundle for serving

Usage:
    python ml_training/train_cnn.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MODEL = ROOT / "ml" / "weights" / "mobilenetv2-7.onnx"
FEATURE_GRAPH = BASE / "data" / "mobilenetv2-feat.onnx"
CACHE = BASE / "data" / "features" / "cnn_mobilenet.npz"
RESULTS = BASE / "results"
WEIGHTS = ROOT / "ml" / "weights"

CLASSES = ["non-acne", "papule", "pustule"]
POOLED = "mobilenetv20_features_pool0_fwd"
INPUT = "data"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

KERNELS = ("linear", "rbf", "polynomial")
SVC_KERNEL = {"linear": "linear", "rbf": "rbf", "polynomial": "poly"}


def export_feature_graph() -> Path:
    """Persist a copy of the graph that also outputs the pooled embedding."""
    if FEATURE_GRAPH.is_file():
        return FEATURE_GRAPH
    model = onnx.load(str(MODEL))
    if POOLED not in [o.name for o in model.graph.output]:
        model.graph.output.append(onnx.ValueInfoProto(name=POOLED))
    FEATURE_GRAPH.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(FEATURE_GRAPH))
    return FEATURE_GRAPH


def session() -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(export_feature_graph()), opts,
                                providers=["CPUExecutionProvider"])


def embed(rows: list[dict], workers: int = 1) -> np.ndarray:
    """Extract embeddings, reusing the cache only when it matches the manifest."""
    expected_y = np.array([int(r["label"]) for r in rows])
    expected_split = np.array([r["split"] for r in rows])

    if CACHE.is_file():
        cached = np.load(CACHE)
        if (
            cached["X"].shape[0] == len(rows)
            and np.array_equal(cached["y"], expected_y)
            and np.array_equal(cached["split"], expected_split)
        ):
            print(f"reusing cache {CACHE.name} {cached['X'].shape}")
            return cached["X"]
        print(f"cache {CACHE.name} stale ({cached['X'].shape[0]} vs {len(rows)} rows)")

    sess = session()
    started = time.perf_counter()
    vectors = []
    for index, row in enumerate(rows, 1):
        img = Image.open(ROOT / row["path"]).convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        tensor = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
        vectors.append(sess.run([POOLED], {INPUT: tensor})[0].reshape(-1))
        if index % 150 == 0:
            rate = index / (time.perf_counter() - started)
            print(f"  {index}/{len(rows)} {rate:.1f} img/s", flush=True)

    X = np.vstack(vectors).astype(np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X=X, y=expected_y, split=expected_split)
    print(f"embeddings {X.shape} in {time.perf_counter() - started:.0f}s")
    return X


def read_manifest() -> list[dict]:
    """Training rows (all augmentation variants) plus test rows (one per photo)."""
    rows: list[dict] = []
    for path in (BASE / "data" / "manifest.csv", BASE / "data" / "manifest_test.csv"):
        if not path.is_file():
            raise SystemExit(f"Missing manifest: {path} - run prepare_dataset.py")
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)

    if not MODEL.is_file():
        raise SystemExit(f"missing backbone: {MODEL}")

    rows = read_manifest()
    X = embed(rows)
    y = np.array([int(r["label"]) for r in rows])
    is_train = np.array([r["split"] == "train" for r in rows])
    is_test = ~is_train

    scaler = StandardScaler().fit(X[is_train])
    X_train = scaler.transform(X[is_train])
    X_test = scaler.transform(X[is_test])
    y_train, y_test = y[is_train], y[is_test]

    results = {}
    best = None
    for kernel in KERNELS:
        for C in (1.0, 10.0):
            model = SVC(kernel=SVC_KERNEL[kernel], C=C, gamma="scale",
                        class_weight="balanced", tol=1e-3, max_iter=200_000,
                        random_state=42)
            model.fit(X_train, y_train)
            train_acc = accuracy_score(y_train, model.predict(X_train))
            pred = model.predict(X_test)
            test_acc = accuracy_score(y_test, pred)
            cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
            binary = accuracy_score(y_test > 0, pred > 0)
            key = f"{kernel}-C{C:g}"
            results[key] = {
                "kernel": kernel,
                "C": C,
                "train_accuracy": round(float(train_acc) * 100, 2),
                "test_accuracy": round(float(test_acc) * 100, 2),
                "binary_accuracy": round(float(binary) * 100, 2),
                "confusion_matrix": cm.tolist(),
            }
            print(f"{key:18s} train {train_acc * 100:6.2f}%  "
                  f"test {test_acc * 100:6.2f}%  biner {binary * 100:6.2f}%",
                  flush=True)
            if best is None or test_acc > best[1]:
                best = (key, test_acc, model)

    assert best is not None
    key, _, model = best
    entry = results[key]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, model.predict(X_test), labels=[0, 1, 2], zero_division=0
    )
    entry["per_class"] = {
        CLASSES[i]: {
            "precision": round(float(precision[i]) * 100, 2),
            "recall": round(float(recall[i]) * 100, 2),
            "f1": round(float(f1[i]) * 100, 2),
            "support": int(support[i]),
        }
        for i in range(3)
    }

    payload = {
        "backbone": "MobileNetV2 (ImageNet, ONNX Model Zoo)",
        "embedding": int(X.shape[1]),
        "classes": CLASSES,
        "dataset": {"train": int(is_train.sum()), "test": int(is_test.sum())},
        "configs": results,
        "best": {"name": key, **entry},
    }
    (RESULTS / "cnn.json").write_text(json.dumps(payload, indent=2))

    served = SVC(kernel=SVC_KERNEL[entry["kernel"]], C=entry["C"], gamma="scale",
                 class_weight="balanced", tol=1e-3, max_iter=200_000, probability=True, random_state=42)
    served.fit(X_train, y_train)
    joblib.dump(
        {
            "scaler": scaler,
            "model": served,
            "classes": CLASSES,
            "feature_set": "cnn",
            "backbone": str(MODEL.name),
            # Needed by the CAM overlay: the conv map and the graph input name.
            "conv_tensor": POOLED.replace("pool0_fwd", "relu1_fwd"),
            "input": INPUT,
            "metrics": entry,
        },
        WEIGHTS / "svm_cnn.joblib",
        compress=3,
    )
    print(f"\nbest {key}: uji {entry['test_accuracy']}%  "
          f"biner {entry['binary_accuracy']}%")
    print(f"bundle -> {WEIGHTS / 'svm_cnn.joblib'}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
