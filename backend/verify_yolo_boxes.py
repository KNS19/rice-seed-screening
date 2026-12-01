"""Check YOLO against the twelve independently drawn single-grain boxes."""
import csv
import json

import cv2

from compare_yolo import OUT, iou
from train import ROOT
from yolo_runtime import boxes
from yolo_train import rgb_photo


def main():
    cv2.setNumThreads(1)
    with (OUT / "yolo-split.csv").open(encoding="utf8") as handle:
        paths = {r["file_id"]: r["path"] for r in csv.DictReader(handle) if r["split"] == "test"}
    with (OUT / "yolo-manual-boxes.csv").open(encoding="utf8") as handle:
        annotations = list(csv.DictReader(handle))
    net = cv2.dnn.readNetFromONNX(str(OUT / "yolo-rice.onnx"))
    confidence = json.loads((OUT / "yolo-threshold.json").read_text(encoding="utf8"))["confidence"]
    details = []
    for row in annotations:
        rgb = rgb_photo(ROOT / paths[row["file_id"]])
        h, w = rgb.shape[:2]
        reference = [float(row[key])*scale for key, scale in zip("xywh", (w, h, w, h))]
        found = boxes(net, rgb, confidence)
        best = max((iou(b, reference) for b in found), default=0.0)
        details.append({"file_id": row["file_id"], "boxes": len(found), "best_iou": best})
    totals = sum(row["boxes"] for row in details)
    matched = sum(row["best_iou"] >= .5 for row in details)
    report = {"confidence": confidence, "images": len(details), "predicted_boxes": totals, "matched_at_iou_50": matched,
              "precision_at_iou_50": matched / max(totals, 1), "recall_at_iou_50": matched / len(details),
              "details": details}
    (OUT / "yolo-manual-check.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print({key: value for key, value in report.items() if key != "details"})


if __name__ == "__main__":
    main()
