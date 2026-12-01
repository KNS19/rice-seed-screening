"""Rebuild the evaluated MobileNetV3 pipeline from its fixed training split."""

import csv
import json
from shutil import copy2

import cv2
import joblib
from pillow_heif import register_heif_opener
from threadpoolctl import threadpool_limits

from compare_yolo import OUT, iou, score
from train import ROOT, models
from vision import locate
from yolo_runtime import EMBEDDER_FILES, boxes, representation
from yolo_train import rgb_photo


def main():
    register_heif_opener()
    cv2.setNumThreads(1)
    report = json.loads((OUT / "yolo-comparison.json").read_text(encoding="utf8"))
    confidence = report["confidence"]
    detector = cv2.dnn.readNetFromONNX(str(OUT / "yolo-rice.onnx"))
    embedder = cv2.dnn.readNetFromONNX(str(OUT / EMBEDDER_FILES["mobilenet"]))
    with (OUT / "yolo-split.csv").open(encoding="utf8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] in ("train", "test")]
    features = {}
    for i, row in enumerate(rows):
        rgb = rgb_photo(ROOT / row["path"])
        reference = max(locate(rgb), key=lambda item: cv2.contourArea(item[1]), default=None)
        found = boxes(detector, rgb, confidence)
        if reference is not None and len(found) == 1 and iou(found[0], reference[0]) >= 0.5:
            features[i] = representation(rgb, found[0], "mobilenet", embedder)
        if (i + 1) % 200 == 0:
            print(f"MobileNet features: {i+1}/{len(rows)}", flush=True)
    train = [i for i in features if rows[i]["split"] == "train"]
    test = [i for i, row in enumerate(rows) if row["split"] == "test"]
    ready = [i for i in test if i in features]
    classifiers = {}
    with threadpool_limits(limits=2):
        for task in ("variety", "quality"):
            model = models()["logistic"].set_params(logisticregression__C=0.1)
            model.fit([features[i] for i in train], [rows[i][task] for i in train])
            predictions = dict(zip(ready, model.predict([features[i] for i in ready])))
            actual = score([rows[i][task] for i in test], [predictions.get(i, "missed") for i in test])
            expected = report["models"]["mobilenet"]["test"][task]
            assert actual["confusion_matrix"] == expected["confusion_matrix"], (task, actual, expected)
            classifiers[task] = model
    deployed = OUT / "yolo-classifier.joblib"
    if joblib.load(deployed)["backbone"] == "resnet50":
        copy2(deployed, OUT / "yolo-classifier-resnet50.joblib")
    temporary = OUT / "yolo-classifier.tmp"
    joblib.dump({"backbone": "mobilenet", "classifiers": classifiers, "confidence": confidence},
                temporary, compress=3)
    temporary.replace(deployed)
    print(f"Released MobileNetV3, reproduced both test confusion matrices ({len(test)} images).")


if __name__ == "__main__":
    main()
