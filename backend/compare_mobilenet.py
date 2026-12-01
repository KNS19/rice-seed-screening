"""Evaluate a frozen CNN on the same holdout as the CPU screening model."""

import csv
import json
import os

from train import ROOT, SEED

os.environ["TORCH_HOME"] = str(ROOT / ".runtime" / "torch")

import cv2
import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

from vision import cnn_input, features, locate, prepare


class Embedder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features
        self.pool = model.avgpool

    def forward(self, images):
        return self.pool(self.features(images)).flatten(1)


def main():
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        pass
    else:
        register_heif_opener()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    net = Embedder(models.mobilenet_v3_small(weights=weights)).eval()
    sample = torch.rand(1, 3, 160, 160, generator=torch.Generator().manual_seed(SEED))
    onnx_path = ROOT / "artifacts/quality-embedding.onnx"
    torch.onnx.export(net, sample, str(onnx_path), opset_version=13, input_names=["rgb"],
                      output_names=["embedding"], dynamo=False)
    onnx_net = cv2.dnn.readNetFromONNX(str(onnx_path))
    onnx_net.setInput(sample.numpy())
    with torch.inference_mode():
        np.testing.assert_allclose(onnx_net.forward(), net(sample).numpy(), rtol=0.002, atol=0.0002)
    with (ROOT / "data/manifest.csv").open(newline="", encoding="utf-8") as handle:
        paths = {row["id"]: row["path"] for row in csv.DictReader(handle)}
    with (ROOT / "artifacts/split.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    images, handcrafted, embeddings = [], [], []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            with Image.open(ROOT / paths[row["file_id"]]) as photo:
                rgb = prepare(ImageOps.exif_transpose(photo))
            candidate = max(locate(rgb), key=lambda item: cv2.contourArea(item[1]))
            handcrafted.append(features(rgb, candidate))
            images.append(torch.from_numpy(cnn_input(rgb, candidate)))
            if len(images) == 32 or index == len(rows):
                batch = torch.stack(images)
                embeddings.extend(net(batch).numpy())
                images.clear()
            if index % 200 == 0:
                print(f"Embedded {index}/{len(rows)}", flush=True)
    embedding = np.asarray(embeddings)
    train = np.array([row["split"] == "train" for row in rows])
    groups = np.array([row["group"] for row in rows])
    joint = np.array([row["variety"] + "/" + row["quality"] for row in rows])
    inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
                 .split(embedding[train], joint[train], groups[train]))
    report = {"model": "ImageNet MobileNetV3-Small frozen features", "train": int(train.sum()),
              "test": int((~train).sum()), "tasks": {}}
    for task in ("variety", "quality"):
        labels = np.array([row[task] for row in rows])
        classes = sorted(set(labels))
        report["tasks"][task] = {}
        for variant, x in (("cnn", embedding), ("cnn_plus_color_shape", np.c_[embedding, handcrafted])):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced", C=0.1))
            scores = cross_val_score(model, x[train], labels[train], cv=inner, scoring="f1_macro")
            model.fit(x[train], labels[train])
            if task == "quality" and variant == "cnn_plus_color_shape":
                joblib.dump(model, ROOT / "artifacts/quality.joblib", compress=3)
            predicted = model.predict(x[~train])
            report["tasks"][task][variant] = {
                "cv_macro_f1": float(scores.mean()),
                "holdout": classification_report(labels[~train], predicted, labels=classes,
                                                  output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(labels[~train], predicted, labels=classes).tolist(),
            }
    (ROOT / "artifacts/mobilenet.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({task: {name: v["holdout"]["macro avg"]["f1-score"] for name, v in variants.items()}
                      for task, variants in report["tasks"].items()}))


if __name__ == "__main__":
    main()
