"""Build group-separated composite boards and train a multi-grain detector."""

import csv
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from train import ROOT
from vision import locate
from yolo_train import WORK, rgb_photo

BATCH = WORK / "batch"


def cutout(rgb):
    candidates = locate(rgb)
    if not candidates:
        return None
    (x, y, w, h), contour = max(candidates, key=lambda item: cv2.contourArea(item[1]))
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    rgba = np.dstack((rgb, mask))[y:y+h, x:x+w]
    return Image.fromarray(rgba)


def make_board(items, rng, count, close):
    size = 512
    base = rng.randint(145, 231)
    rgb = np.full((size,size,3), (base+5,base+4,base), dtype=np.float32)
    rgb += np.linspace(-12, 12, size, dtype=np.float32)[None,:,None]
    board = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    grid = 3 if count <= 9 else 4
    if close:
        grid = 6
    inset = 22 if not close else 50
    cell = (size-2*inset)/grid
    layout = (rng.sample(range(grid*grid),count) if not close
              else rng.sample([7,8,9,10,13,14,15,16,19,20,21,22,25,26,27,28],count))
    labels = []
    for tile in layout:
        sample = rng.choice(items).copy()
        extent = rng.randint(38, 74) if not close else rng.randint(65, 89)
        sample.thumbnail((extent, extent), Image.Resampling.LANCZOS)
        # Ensure small source cutouts still vary in scale.
        factor = extent / max(sample.size)
        if factor > 1:
            sample = sample.resize(tuple(max(2,round(d*factor)) for d in sample.size), Image.Resampling.LANCZOS)
        sample = sample.rotate(rng.randrange(360), resample=Image.Resampling.BICUBIC, expand=True)
        tight = sample.getchannel("A").getbbox()
        if tight is None:
            continue
        sample = sample.crop(tight)
        w,h = sample.size
        cx = round(inset+(tile%grid+.5)*cell+rng.uniform(-9,9))
        cy = round(inset+(tile//grid+.5)*cell+rng.uniform(-9,9))
        x,y = cx-w//2,cy-h//2
        board.paste(sample,(x,y),sample)
        labels.append((x,y,w,h))
    return board, labels


def build():
    from pillow_heif import register_heif_opener
    register_heif_opener()
    with (ROOT / "artifacts/yolo-split.csv").open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    for split, total, sample_count in (("train",120,75),("val",24,35),("test",36,45)):
        rng = random.Random({"train":452,"val":573,"test":604}[split])
        pool = [r for r in rows if r["split"]==split]
        images, labels = BATCH / "images" / split, BATCH / "labels" / split
        images.mkdir(parents=True,exist_ok=True)
        labels.mkdir(parents=True,exist_ok=True)
        items = [cutout(rgb_photo(ROOT / r["path"])) for r in rng.sample(pool,sample_count)]
        items = [p for p in items if p is not None]
        for i in range(total):
            count = (3,6,9,12)[i%4]
            board, rectangles = make_board(items,rng,count,close=(i%3==1))
            board.save(images / f"board-{i:03}.jpg",quality=90)
            lines = [f"0 {(x+w/2)/512:.7f} {(y+h/2)/512:.7f} {w/512:.7f} {h/512:.7f}" for x,y,w,h in rectangles]
            (labels / f"board-{i:03}.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
        if split != "test":
            source = WORK / "weak_boxes"
            for image in sorted((source/"images"/split).glob("*.jpg"))[::2]:
                shutil.copy2(image,images / image.name)
                shutil.copy2(source/"labels"/split/f"{image.stem}.txt",labels/f"{image.stem}.txt")
            for i in range(5):
                blank,_ = make_board(items,rng,0,False)
                blank.save(images / f"blank-{i}.jpg")
                (labels / f"blank-{i}.txt").write_text("",encoding="utf8")
    yaml = BATCH / "rice.yaml"
    yaml.write_text(f"path: {BATCH.as_posix()}\ntrain: images/train\nval: images/val\nnames: [paddy]\n")
    return yaml


def main():
    os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["MPLCONFIGDIR"] = str(WORK / "mpl")
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    yaml = build()
    model = YOLO(str(ROOT/"artifacts/yolo-rice.pt"))
    model.train(data=str(yaml), imgsz=416, epochs=7,batch=12,device="cpu",
                workers=0,project=str(BATCH),name="fit",exist_ok=True,
                plots=False,mosaic=0,amp=False,verbose=False,seed=604,close_mosaic=0)
    sys.path.append(str(ROOT/".runtime/onnx"))
    best = BATCH / "fit/weights/best.pt"
    export = YOLO(str(best)).export(format="onnx",imgsz=416,simplify=False,opset=12)
    shutil.copy2(export, ROOT / "artifacts/yolo-batch.onnx")


if __name__ == "__main__":
    main()
