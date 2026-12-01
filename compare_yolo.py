"""Compare exactly three classifiers behind a shared YOLO detector."""
import csv
import json
import time
from collections import Counter

import cv2
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from threadpoolctl import threadpool_limits

from train import ROOT, models
from vision import locate
from yolo_runtime import EMBEDDER_FILES, boxes, representation
from yolo_train import rgb_photo

OUT = ROOT / "artifacts"
BACKBONES = EMBEDDER_FILES


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    overlap = max(0, min(x+w, u+p) - max(x, u)) * max(0, min(y+h, v+q) - max(y, v))
    return overlap / (w*h + p*q - overlap)


def score(truth, pred):
    classes = sorted(set(truth))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=classes, zero_division=0
    )
    return {"accuracy": accuracy_score(truth, pred), "macro_f1": float(f1.mean()),
            "macro_recall": float(recall.mean()), "macro_precision": float(precision.mean()),
            "labels": {label: {"precision": p, "recall": r, "f1": f, "support": int(n)}
                       for label, p, r, f, n in zip(classes, precision, recall, f1, support)},
            "confusion_matrix_order": classes + ["missed"],
            "confusion_matrix": confusion_matrix(truth, pred, labels=classes + ["missed"]).tolist()}


def main():
    from pillow_heif import register_heif_opener
    register_heif_opener()
    cv2.setNumThreads(1)
    with (OUT / "yolo-split.csv").open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    names = ("train", "val", "test")
    groups = {s: {row["group"] for row in rows if row["split"] == s} for s in names}
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"]
                or groups["val"] & groups["test"])
    detector = cv2.dnn.readNetFromONNX(str(OUT / "yolo-rice.onnx"))
    confidence = json.loads((OUT / "yolo-threshold.json").read_text(encoding="utf8"))["confidence"]
    nets = {name: cv2.dnn.readNetFromONNX(str(OUT / filename)) if filename else None
            for name, filename in BACKBONES.items()}
    features = {name: {} for name in BACKBONES}
    detection = {split: Counter() for split in names}
    timings = {name: [] for name in BACKBONES}
    for i, row in enumerate(rows, 1):
        rgb = rgb_photo(ROOT / row["path"])
        reference = max(locate(rgb), key=lambda item: cv2.contourArea(item[1]), default=None)
        start = time.perf_counter()
        found = boxes(detector, rgb, confidence)
        detect_ms = (time.perf_counter() - start) * 1000
        stats = detection[row["split"]]
        stats["files"] += 1
        stats["boxes"] += len(found)
        stats["single_box"] += len(found) == 1
        stats["weak_reference_count"] += reference is not None
        if reference is not None and found:
            stats["weak_iou50_matched"] += max(iou(box, reference[0]) for box in found) >= .5
        # One-grain test images require exactly one output. A wrong or missing
        # localization counts as a missed prediction in the end-to-end score.
        if reference is not None and len(found) == 1 and iou(found[0], reference[0]) >= .5:
            stats["eligible_crop"] += 1
            for name, net in nets.items():
                tick = time.perf_counter()
                features[name][i-1] = representation(rgb, found[0], name, net)
                if row["split"] == "test":
                    timings[name].append(detect_ms + (time.perf_counter() - tick) * 1000)
        if i % 200 == 0:
            print(f"YOLO + features: {i}/{len(rows)}", flush=True)
    report = {"confidence": confidence,
              "splits": {s: {"groups": sorted(groups[s]), **detection[s]} for s in names},
              "box_reference": "largest color contour; weak labels, not manually annotated",
              "models": {}}
    estimators = {}
    with threadpool_limits(limits=2):
        for name, encoded in features.items():
            train = [i for i in encoded if rows[i]["split"] == "train"]
            estimator = models()["forest"] if name == "random_forest" else models()["logistic"]
            if name != "random_forest":
                estimator.set_params(logisticregression__C=0.1)
            estimators[name] = {}
            result = {"val": {}, "test": {}}
            for task in ("variety", "quality"):
                classifier = clone(estimator).fit([encoded[i] for i in train], [rows[i][task] for i in train])
                estimators[name][task] = classifier
                for split in ("val", "test"):
                    indices = [i for i, row in enumerate(rows) if row["split"] == split]
                    ready = [i for i in indices if i in encoded]
                    predicted = dict(zip(ready, classifier.predict([encoded[i] for i in ready]))) if ready else {}
                    result[split][task] = score([rows[i][task] for i in indices],
                                                [predicted.get(i, "missed") for i in indices])
            result["selection_score"] = float(np.mean([r["macro_f1"] for r in result["val"].values()]))
            if timings[name]:
                result["test_detector_features_p95_ms"] = float(np.percentile(timings[name], 95))
            report["models"][name] = result
    winner = max(report["models"], key=lambda name: report["models"][name]["selection_score"])
    report["winner"] = winner
    joblib.dump({"backbone": winner, "classifiers": estimators[winner], "confidence": confidence},
                OUT / "yolo-classifier.joblib", compress=3)
    (OUT / "yolo-comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({name: value["selection_score"] for name, value in report["models"].items()}))
    print(f"Selected on validation only: {winner}")


if __name__ == "__main__":
    main()
