"""Make a fixed capture-group split and train one shared YOLOv8n detector."""
import csv
import os
import random
from collections import defaultdict

import cv2
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from train import ROOT, SEED
from vision import balance_light_background, brighten_dim_background, locate, prepare

WORK = ROOT / ".runtime" / "yolo"


def rgb_photo(path):
    with Image.open(path) as source:
        return brighten_dim_background(balance_light_background(prepare(ImageOps.exif_transpose(source))))


def prepare_data():
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with (ROOT / "data/manifest.csv").open(encoding="utf8") as handle:
        paths = {item["id"]: item["path"] for item in csv.DictReader(handle)}
    with (ROOT / "artifacts/split.csv").open(encoding="utf8") as handle:
        original = list(csv.DictReader(handle))
    develop = [item for item in original if item["split"] == "train"]
    strata = [f"{item['variety']}/{item['quality']}" for item in develop]
    groups = [item["group"] for item in develop]
    splits = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    expected = set(strata)
    possible = [(a, b) for a, b in splits.split(develop, strata, groups)
                if {strata[i] for i in a} == {strata[i] for i in b} == expected]
    train, val = min(possible, key=lambda pair: abs(len(pair[1]) - 0.2 * len(original)))
    rows = []
    for name, collection in (("train", [develop[i] for i in train]),
                             ("val", [develop[i] for i in val]),
                             ("test", [item for item in original if item["split"] == "test"])):
        rows.extend({**item, "split": name, "path": paths[item["file_id"]]} for item in collection)
    output = ROOT / "artifacts/yolo-split.csv"
    with output.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            buckets[row["split"], row["variety"], row["quality"]].append(row)
    data = WORK / "weak_boxes"
    for (split, _, _), items in sorted(buckets.items()):
        images, labels = data / "images" / split, data / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for row in rng.sample(items, min(len(items), 48 if split == "train" else 8)):
            rgb = rgb_photo(ROOT / row["path"])
            candidates = locate(rgb)
            if not candidates:
                continue
            (x, y, w, h), _ = max(candidates, key=lambda item: cv2.contourArea(item[1]))
            key = row["file_id"]
            height, width = rgb.shape[:2]
            picture = Image.fromarray(rgb)
            picture.thumbnail((384, 384))
            picture.save(images / f"{key}.jpg", quality=91)
            box = ((x+w/2)/width, (y+h/2)/height, w/width, h/height)
            (labels / f"{key}.txt").write_text("0 " + " ".join(f"{v:.7f}" for v in box) + "\n")
    yaml = WORK / "rice.yaml"
    yaml.write_text(f"path: {data.as_posix()}\ntrain: images/train\nval: images/val\nnames: [paddy]\n")
    return yaml


def main():
    import sys
    os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["MPLCONFIGDIR"] = str(WORK / "mpl")
    from ultralytics import YOLO, settings
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    settings.update({"sync": False, "weights_dir": str(WORK), "datasets_dir": str(WORK),
                     "runs_dir": str(WORK)})
    yaml = prepare_data()
    model = YOLO(str(WORK / "yolov8n.pt"))
    model.train(data=str(yaml), imgsz=320, epochs=5, batch=12, device=0 if torch.cuda.is_available() else "cpu",
                workers=0, project=str(WORK), name="rice", exist_ok=True, plots=False, seed=SEED,
                mosaic=0.0, amp=False, hsv_h=0.02, hsv_v=0.25)
    sys.path.append(str(ROOT / ".runtime/onnx"))
    from shutil import copy2
    best = WORK / "rice/weights/best.pt"
    copy2(best, ROOT / "artifacts/yolo-rice.pt")
    result = YOLO(str(best)).export(format="onnx", imgsz=320, simplify=False, opset=12)
    copy2(result, ROOT / "artifacts/yolo-rice.onnx")


if __name__ == "__main__":
    main()
