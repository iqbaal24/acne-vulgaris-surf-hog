"""Train the class-activation bundle used by the marker overlay.

Produces ml/weights/svm_cam.joblib:
    scaler      StandardScaler fitted on pooled conv features
    model       LinearSVC (linear weights are what make CAM possible)
    coef        unscaled per-class weights
    conv_tensor name of the last conv map in the ONNX graph
    input       ONNX input name
    metrics     accuracy of this probe

Also exports ml/weights/mobilenetv2-conv.onnx, a copy of the backbone that
exposes the 7x7x1280 map.

Usage:
    python ml_training/train_cam.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MODEL = ROOT / "ml" / "weights" / "mobilenetv2-7.onnx"
CONV_ONNX = ROOT / "ml" / "weights" / "mobilenetv2-conv.onnx"
BUNDLE = ROOT / "ml" / "weights" / "svm_cam.joblib"
RESULTS = BASE / "results" / "cam.json"

CONV = "mobilenetv20_features_relu1_fwd"
INPUT = "data"
CLASSES = ["non-acne", "papule", "pustule"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def export_conv_graph() -> Path:
    if CONV_ONNX.is_file():
        return CONV_ONNX
    model = onnx.load(str(MODEL))
    model.graph.output.append(onnx.ValueInfoProto(name=CONV))
    onnx.save(model, str(CONV_ONNX))
    return CONV_ONNX


def session() -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(export_conv_graph()), opts,
                                providers=["CPUExecutionProvider"])


def pooled_features(sess, path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    tensor = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
    fmap = sess.run([CONV], {INPUT: tensor})[0][0]
    return fmap.mean(axis=(1, 2))


def main() -> None:
    if not MODEL.is_file():
        raise SystemExit(f"missing backbone: {MODEL}")

    with open(BASE / "data" / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test_manifest = BASE / "data" / "manifest_test.csv"
    if test_manifest.is_file():
        with open(test_manifest, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    sess = session()

    X = np.vstack([pooled_features(sess, ROOT / r["path"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    is_train = np.array([r["split"] == "train" for r in rows])
    is_test = ~is_train

    scaler = StandardScaler().fit(X[is_train])
    clf = LinearSVC(C=0.01, max_iter=20000, random_state=42)
    clf.fit(scaler.transform(X[is_train]), y[is_train])

    pred = clf.predict(scaler.transform(X[is_test]))
    acc = accuracy_score(y[is_test], pred)
    cm = confusion_matrix(y[is_test], pred, labels=[0, 1, 2])
    print(f"LinearSVC CAM probe: test {acc * 100:.2f}%")
    print(cm)

    # Unscale the weights so they apply to raw pooled features.
    coef = clf.coef_ / scaler.scale_[None, :]

    joblib.dump(
        {
            "scaler": scaler,
            "model": clf,
            "coef": coef,
            "classes": CLASSES,
            "conv_tensor": CONV,
            "input": INPUT,
            "accuracy": round(float(acc) * 100, 2),
        },
        BUNDLE,
        compress=3,
    )

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({
        "probe": "LinearSVC on MobileNetV2 pooled conv features (for CAM)",
        "test_accuracy": round(float(acc) * 100, 2),
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
    }, indent=2), encoding="utf-8")

    print(f"bundle -> {BUNDLE}")
    print(f"conv   -> {CONV_ONNX}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
