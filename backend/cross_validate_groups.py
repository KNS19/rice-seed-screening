"""Audit shape and color classifier stability without changing the deployed model."""

import json
from collections import Counter

import cv2
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from train import ROOT, collect, models


def main():
    cv2.setNumThreads(1)
    records, excluded = collect()
    x = np.array([record[0] for record in records])
    y = np.array([record[1] for record in records])
    groups = np.array([record[2] for record in records])
    joint = np.array(["/".join(pair) for pair in y])
    sizes = dict(Counter(groups))
    report = {"images": len(records), "group_sizes": sizes, "excluded": excluded, "runs": {}}
    for seed in (2026, 630, 97):
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                     .split(x, joint, groups))
        run = {"fold_sizes": [len(test) for _, test in folds], "tasks": {}}
        for column, task in enumerate(("variety", "quality")):
            labels = y[:, column]
            group_scores = {}
            for name, model in models().items():
                predictions = np.empty_like(labels)
                for train, test in folds:
                    assert not set(groups[train]) & set(groups[test])
                    model.fit(x[train], labels[train])
                    predictions[test] = model.predict(x[test])
                group_scores[name] = round(float(f1_score(labels, predictions, average="macro")), 6)
            run["tasks"][task] = group_scores
        report["runs"][seed] = run
    path = ROOT / "artifacts/group-cv-audit.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(path.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
