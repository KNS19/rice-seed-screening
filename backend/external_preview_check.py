"""Record detection behavior on the four public Rang dataset previews."""

import argparse
import io
import json

from app import ROOT, app

SOURCE = "https://universe.roboflow.com/rang-jjxs0/test_rang"
PREVIEWS = {
    "01pRfeZC0B4fnubriRN7": ("many separated, some close together", None),
    "0Djv4TB3B9kUT6XdJy9q": ("one grain against a blue background", 1),
    "0xGgI8HqPiMhrMV8LwOH": ("four separated grains against a dark background", 4),
    "2V4dFWVR1qtb2r3aARO9": ("dense overlapping pile", None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    options = parser.parse_args()
    app.config["BALANCE_LIGHT_BACKGROUND"] = not options.legacy
    app.config["SCREEN_PIPELINE"] = "legacy"
    app.config["RECOVER_DIM_BACKGROUND"] = not options.legacy
    results = []
    with app.test_client() as client:
        for key, (scene, manual_count) in PREVIEWS.items():
            photo = ROOT / "data/external/rang-preview" / f"{key}.jpg"
            response = client.post("/api/screen", data={"photo": (io.BytesIO(photo.read_bytes()), photo.name)})
            results.append({"sample": key, "scene": scene, "manual_count": manual_count,
                            "http_status": response.status_code,
                            "detected": len(response.json.get("grains", ()))})
    report = {"source": SOURCE, "attribution": "test_rang Dataset by Rang, CC BY 4.0",
              "pipeline": "legacy" if options.legacy else "light-background white balance and brightness",
              "scope": "Public 200-pixel thumbnails, no variety or condition evaluation", "results": results}
    filename = "preview-external-v1.json" if options.legacy else "preview-external.json"
    (ROOT / "artifacts" / filename).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
