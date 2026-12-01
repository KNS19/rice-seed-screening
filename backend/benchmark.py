"""Measure local request latency on the reserved single-grain photos."""

import argparse
import csv
import io
import json
import platform
import time
from collections import Counter

import numpy as np
from PIL import Image, ImageOps

from app import ROOT, app
from vision import prepare

try:
    from pillow_heif import register_heif_opener
except ImportError:
    pass
else:
    register_heif_opener()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", action="store_true", help="Measure and save the current YOLO web pipeline.")
    options = parser.parse_args()
    if not options.yolo:
        app.config["SCREEN_PIPELINE"] = "legacy"
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    source = {row["id"]: row["path"] for row in manifest}
    with (ROOT / "artifacts/split.csv").open(encoding="utf-8", newline="") as handle:
        test = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    timings = []
    counts = []
    decisions = Counter()
    mixed = [row for row in manifest if row["category"] == "kdml105/mixed"]
    mixed_counts = Counter()
    results = {"machine": platform.machine(), "processor": platform.processor(),
               "method": "Flask test client, browser-like resized JPEGs, one request at a time"}
    with app.test_client() as client:
        for row in test:
            with Image.open(ROOT / source[row["file_id"]]) as picture:
                jpeg = io.BytesIO()
                Image.fromarray(prepare(ImageOps.exif_transpose(picture))).save(jpeg, "JPEG", quality=88)
                jpeg.seek(0)
            start = time.perf_counter()
            response = client.post("/api/screen", data={"photo": (jpeg, "photo.jpg")})
            timings.append((time.perf_counter() - start) * 1000)
            if response.status_code == 200:
                grains = response.json["grains"]
                counts.append(len(grains))
                if len(grains) == 1:
                    for task in ("variety", "quality"):
                        label = grains[0][task]
                        decisions[task + "_answered"] += label != "uncertain"
                        decisions[task + "_correct"] += label == row[task]
        for row in mixed:
            try:
                with Image.open(ROOT / row["path"]) as picture:
                    jpeg = io.BytesIO()
                    Image.fromarray(prepare(ImageOps.exif_transpose(picture))).save(jpeg, "JPEG", quality=88)
                    jpeg.seek(0)
            except OSError:
                mixed_counts["decode_failed"] += 1
                continue
            response = client.post("/api/screen", data={"photo": (jpeg, "photo.jpg")})
            if response.status_code == 200:
                mixed_counts[str(len(response.json["grains"]))] += 1
            else:
                mixed_counts["http_error"] += 1
    results.update(requests=len(timings), success=len(counts),
                   single_candidate=sum(count == 1 for count in counts),
                   zero_candidates=counts.count(0),
                   decisions=dict(decisions),
                   mixed_folder={"manually_observed_count_per_photo": 1, "photos": len(mixed),
                                 "candidate_counts": dict(mixed_counts)},
                   p50_ms=round(float(np.percentile(timings[1:], 50)), 2),
                   p95_ms=round(float(np.percentile(timings[1:], 95)), 2),
                   first_request_ms=round(timings[0], 2))
    try:
        import psutil
    except ImportError:
        pass
    else:
        memory = psutil.Process().memory_info()
        results["process_rss_mib"] = round(memory.rss / 2**20, 1)
        if hasattr(memory, "peak_wset"):
            results["peak_working_set_mib"] = round(memory.peak_wset / 2**20, 1)
    filename = "yolo-web-latency.json" if options.yolo else "latency.json"
    (ROOT / "artifacts" / filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
