"""Compare detectors on fixed synthetic scenes and choose threshold on validation."""

import json

import cv2
import numpy as np

from compare_yolo import OUT, iou
from train_batch_detector import BATCH
from train import ROOT
from vision import balance_light_background, brighten_dim_background
from yolo_runtime import boxes


def normalize(image):
    return brighten_dim_background(balance_light_background(image))


def measure(net, cases, size, threshold):
    expected = found = matched = exact = delta = 0
    for image, reference in cases:
        prediction = boxes(net, image, threshold, size=size)
        available = set(range(len(reference)))
        for box in prediction:
            if not available:
                continue
            best = max(available, key=lambda i: iou(box, reference[i]))
            if iou(box, reference[best]) >= .5:
                available.remove(best)
                matched += 1
        expected += len(reference)
        found += len(prediction)
        exact += len(reference) == len(prediction)
        delta += abs(len(reference)-len(prediction))
    return {"images":len(cases), "expected_grains":expected, "boxes":found,
            "matches_iou50":matched,"precision":matched/max(found,1),"recall":matched/max(expected,1),
            "f1":2*matched/max(found+expected,1),"exact_count":exact,"count_mae":delta/len(cases)}


def read(split):
    cases = []
    for path in sorted((BATCH/"images"/split).glob("board-*.jpg")):
        image = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        labels = (BATCH/"labels"/split/f"{path.stem}.txt").read_text().splitlines()
        reference = []
        for label in labels:
            _, cx, cy, w, h = map(float,label.split())
            reference.append(((cx-w/2)*512,(cy-h/2)*512,w*512,h*512))
        cases.append((normalize(image),reference))
    return cases


def main():
    cv2.setNumThreads(1)
    old = cv2.dnn.readNetFromONNX(str(OUT/"yolo-rice.onnx"))
    new = cv2.dnn.readNetFromONNX(str(OUT/"yolo-batch.onnx"))
    val, test = read("val"), read("test")
    thresholds = {c:measure(new,val,416,c) for c in (.1,.2,.3,.4,.5,.6)}
    chosen = max(thresholds,key=lambda c:(thresholds[c]["f1"],-thresholds[c]["count_mae"]))
    result = {"validation":thresholds,"threshold":chosen,
              "baseline_test":measure(old,test,320,.1),"batch_test":measure(new,test,416,chosen),
              "scope":"Synthetic boards from distinct capture-group splits; IoU 0.50."}
    external = ROOT / "data/external/rang-preview"
    result["external_preview_counts"] = {}
    for path in sorted(external.glob("*.jpg")):
        image = normalize(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))
        result["external_preview_counts"][path.stem] = {
            "baseline": len(boxes(old,image,.1,size=320)),
            "batch": len(boxes(new,image,chosen,size=416)),
        }
    (OUT/"multi-grain-evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (OUT/"yolo-batch-config.json").write_text(json.dumps({"size":416,"confidence":chosen}),encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
