"""Recheck a frozen release under repeatable changes to its existing holdout."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app import ROOT, app
from vision import brighten_dim_background, prepare


def variants(rgb):
    yield "reference", rgb
    yield "dim", cv2.convertScaleAbs(rgb, alpha=0.65)
    yield "warm", np.clip(rgb * [1.07, 0.97, 0.80], 0, 255).astype(np.uint8)
    yield "cool", np.clip(rgb * [0.83, 0.98, 1.10], 0, 255).astype(np.uint8)
    yield "blur", cv2.GaussianBlur(rgb, (11, 11), 2.5)
    yield "rotate", np.ascontiguousarray(np.rot90(rgb))


def screen(client, pixels):
    payload = io.BytesIO()
    Image.fromarray(pixels).save(payload, "JPEG", quality=88)
    payload.seek(0)
    response = client.post("/api/screen", data={"photo": (payload, "test.jpg")})
    if response.status_code != 200:
        raise RuntimeError(f"Screening failed: {response.status_code} {response.json}")
    return response.json["grains"]


def neutral_background(rgb):
    # The documented capture workflow uses a white background around the grain.
    border = np.concatenate((rgb[:20].reshape(-1, 3), rgb[-20:].reshape(-1, 3),
                             rgb[:, :20].reshape(-1, 3), rgb[:, -20:].reshape(-1, 3)))
    reference = np.median(border, axis=0)
    if reference.min() < 85 or reference.max() / reference.min() > 1.45:
        return rgb
    gains = np.clip(reference.mean() / reference, 0.8, 1.25)
    return np.clip(rgb * gains, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neutral", action="store_true", help="Evaluate experimental border white balance.")
    parser.add_argument("--legacy", action="store_true", help="Run the release without white balancing.")
    parser.add_argument("--exposure", action="store_true", help="Compare experimental brightness recovery.")
    parser.add_argument("--without-exposure", action="store_true", help="Run the white-balance-only release.")
    parser.add_argument("--groups", action="store_true", help="Measure the frozen release by held-out capture group.")
    parser.add_argument("--output", default=None, help="Optional basename for a distinct result file.")
    options = parser.parse_args()
    if options.groups and options.neutral:
        parser.error("--groups and --neutral are separate experiments")
    if options.exposure and (options.groups or options.neutral or options.legacy):
        parser.error("--exposure compares the current release in isolation")
    if options.output and (Path(options.output).name != options.output or not options.output.endswith(".json")):
        parser.error("--output must be a JSON basename")
    app.config["BALANCE_LIGHT_BACKGROUND"] = not (options.legacy or options.neutral)
    app.config["SCREEN_PIPELINE"] = "legacy"
    app.config["RECOVER_DIM_BACKGROUND"] = not (
        options.legacy or options.neutral or options.exposure or options.without_exposure
    )
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        pass
    else:
        register_heif_opener()
    with (ROOT / "data/manifest.csv").open(encoding="utf8") as handle:
        paths = {row["id"]: row["path"] for row in csv.DictReader(handle)}
    with (ROOT / "artifacts/split.csv").open(encoding="utf8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    metrics = {}
    tiles = []
    with app.test_client() as client:
        for row in rows:
            with Image.open(ROOT / paths[row["file_id"]]) as photo:
                image = prepare(ImageOps.exif_transpose(photo))
            scenarios = [(row["group"], image)] if options.groups else variants(image)
            for scenario, pixels in scenarios:
                if options.exposure:
                    if scenario not in ("reference", "dim"):
                        continue
                    pixels = brighten_dim_background(pixels)
                if options.neutral:
                    pixels = neutral_background(pixels)
                grains = screen(client, pixels)
                result = metrics.setdefault(scenario, Counter())
                result["photos"] += 1
                result[f"count_{len(grains)}"] += 1
                if len(grains) == 1:
                    for task in ("variety", "quality"):
                        result[f"{task}_answered"] += grains[0][task] != "uncertain"
                        result[f"{task}_correct"] += grains[0][task] == row[task]
            if not (options.exposure or options.groups):
                tiles.append(cv2.resize(image, (360, 360), interpolation=cv2.INTER_AREA))
        composites = Counter()
        for index in range(0, len(tiles) - 3, 4):
            a, b, c, d = tiles[index:index + 4]
            board = np.vstack((np.hstack((a, b)), np.hstack((c, d))))
            if options.neutral:
                board = neutral_background(board)
            composites[f"count_{len(screen(client, board))}"] += 1
    output = {"single_grain": metrics, "four_grain_composites": composites,
              "note": "Each altered photo derives from existing holdout. Composite tiles are synthetic and separated."}
    filename = "stress-test.json"
    if options.groups:
        filename = "stress-test-groups.json"
    elif options.neutral:
        filename = "stress-test-neutral.json"
    elif options.exposure:
        filename = "stress-test-exposure.json"
    path = ROOT / "artifacts" / (options.output or filename)
    path.write_text(json.dumps(output, indent=2), encoding="utf8")
    print(path.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
