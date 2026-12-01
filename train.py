"""Compare CPU baselines on the same capture-group holdout and save evidence."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vision import features, locate, prepare

ROOT = Path(__file__).resolve().parent
SEED = 2026


def collect():
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        supported = {"ok"}
    else:
        register_heif_opener()
        supported = {"ok", "heic"}
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = {}
    records = []
    counts = Counter()
    conflicts = set()
    for index, row in enumerate(rows, 1):
        if index % 200 == 0:
            print(f"Processed {index}/{len(rows)} photos", flush=True)
        variety, quality = row["category"].split("/")
        if quality == "mixed" or row["status"] not in supported:
            counts["excluded_" + row["status"] + ("_mixed" if quality == "mixed" else "")] += 1
            continue
        try:
            with Image.open(ROOT / row["path"]) as source:
                upright = ImageOps.exif_transpose(source)
                exif = upright.getexif()
                timestamp = str(exif.get_ifd(34665).get(36867, exif.get(306, "")))
                camera = str(exif.get(272, ""))
                image = prepare(upright)
        except (OSError, ValueError):
            counts["decode_failed"] += 1
            continue
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        label = (variety, quality)
        if digest in seen:
            counts["duplicate_pixels"] += 1
            if seen[digest] != label:
                conflicts.add(digest)
            continue
        seen[digest] = label
        candidates = locate(image)
        if not candidates:
            counts["no_candidate"] += 1
            continue
        largest = max(candidates, key=lambda candidate: cv2.contourArea(candidate[1]))
        match = re.search(r"\d+", row["name"])
        group = f"{camera}/{timestamp[:13]}" if re.match(r"\d{4}:\d{2}:\d{2} \d{2}", timestamp) else f"filename/{int(match[0]) // 150 if match else 'unknown'}"
        records.append((features(image, largest), label, group, row["id"], digest))
    return [record for record in records if record[4] not in conflicts], {
        **counts, "conflicting_pixel_hashes": len(conflicts)
    }


def models():
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "forest": RandomForestClassifier(n_estimators=100, max_depth=9, min_samples_leaf=3,
                                         class_weight="balanced", random_state=SEED, n_jobs=2),
    }


def main():
    cv2.setNumThreads(1)
    records, excluded = collect()
    x = np.array([row[0] for row in records])
    y = np.array([row[1] for row in records])
    groups = np.array([row[2] for row in records])
    joint = np.array(["/".join(pair) for pair in y])
    if len(set(groups)) < 5:
        raise SystemExit("Need at least five independent photo groups.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(x, joint, groups))
    expected = set(joint)
    eligible = [(train, test) for train, test in splits
                if set(joint[train]) == expected and set(joint[test]) == expected]
    if not eligible or len(expected) != 4:
        raise SystemExit("A group holdout containing all four label combinations is unavailable.")
    train, test = min(eligible, key=lambda pair: abs(len(pair[1]) / len(x) - 0.2))
    inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
                 .split(x[train], joint[train], groups[train]))
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    report = {"seed": SEED, "train": len(train), "test": len(test),
              "train_labels": dict(Counter(joint[train])), "test_labels": dict(Counter(joint[test])),
              "train_groups": sorted(set(groups[train])), "test_groups": sorted(set(groups[test])),
              "group_unit": "EXIF camera/hour or filename blocks of 150", "excluded": excluded, "tasks": {}}
    with (output / "split.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("file_id", "split", "group", "variety", "quality"))
        for name, indices in (("train", train), ("test", test)):
            for i in indices:
                writer.writerow((records[i][3], name, groups[i], *y[i]))
    selected = {}
    for column, task in enumerate(("variety", "quality")):
        labels = y[:, column]
        classes = sorted(set(labels))
        results = {}
        fitted = {}
        for name, model in models().items():
            scores = []
            for a, b in inner:
                model.fit(x[train[a]], labels[train[a]])
                summary = classification_report(labels[train[b]], model.predict(x[train[b]]),
                                                labels=classes, output_dict=True, zero_division=0)
                scores.append(summary["macro avg"]["f1-score"])
            model.fit(x[train], labels[train])
            prediction = model.predict(x[test])
            results[name] = {
                "cv_macro_f1": float(np.mean(scores)),
                "holdout": classification_report(labels[test], prediction, labels=classes,
                                                  output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(labels[test], prediction, labels=classes).tolist(),
            }
            fitted[name] = model
        winner = max(("logistic", "forest"), key=lambda name: results[name]["cv_macro_f1"])
        report["tasks"][task] = {"classes": classes, "selected": winner, "models": results}
        selected[task] = fitted[winner]
    joblib.dump(selected, output / "screening.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: [v["selected"], v["models"][v["selected"]]["holdout"]["macro avg"]["f1-score"]]
                      for k, v in report["tasks"].items()}))


if __name__ == "__main__":
    main()
