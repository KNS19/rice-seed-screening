"""Choose the YOLO confidence threshold using validation contours only."""
import csv
import json

import cv2
from pillow_heif import register_heif_opener

from compare_yolo import OUT, iou
from train import ROOT
from vision import locate
from yolo_runtime import boxes
from yolo_train import rgb_photo


def main():
    register_heif_opener()
    cv2.setNumThreads(1)
    with (OUT / "yolo-split.csv").open(encoding="utf8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    net = cv2.dnn.readNetFromONNX(str(OUT / "yolo-rice.onnx"))
    cutoffs = (.03, .05, .08, .10, .13, .16, .20, .25, .30)
    exact_matches = {value: 0 for value in cutoffs}
    for row in rows:
        rgb = rgb_photo(ROOT / row["path"])
        reference = max(locate(rgb), key=lambda item: cv2.contourArea(item[1]), default=None)
        if reference is None:
            continue
        predictions = boxes(net, rgb, cutoffs[0] - .001, with_scores=True)
        for cutoff in cutoffs:
            found = [box for box, confidence in predictions if confidence > cutoff]
            if len(found) == 1 and iou(found[0], reference[0]) >= .5:
                exact_matches[cutoff] += 1
    # Prefer the higher confidence threshold on a tie.
    cutoff = max(cutoffs, key=lambda value: (exact_matches[value], value))
    result = {"validation_images": len(rows), "confidence": cutoff, "one_box_at_iou50": exact_matches}
    (OUT / "yolo-threshold.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
