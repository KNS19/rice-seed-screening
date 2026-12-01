"""Create a deploy ZIP on D without including the original photos."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import joblib

from yolo_runtime import EMBEDDER_FILES

ROOT = Path(__file__).resolve().parent
FILES = ["app.py", "vision.py", "yolo_runtime.py", "requirements.txt", "Procfile", ".python-version",
         "Dockerfile", "vercel.json",
         "templates/index.html", "templates/welcome.html", "static/screen.css", "static/screen.js",
         "static/inspection-sample.jpg", "static/multi-grain-example.jpg",
         "artifacts/yolo-rice.onnx", "artifacts/yolo-classifier.joblib",
         "artifacts/yolo-batch.onnx", "artifacts/yolo-batch-config.json"]


def main():
    config = joblib.load(ROOT / "artifacts/yolo-classifier.joblib")
    embedder = EMBEDDER_FILES[config["backbone"]]
    files = FILES + ([f"artifacts/{embedder}"] if embedder else [])
    for name in files:
        if not (ROOT / name).is_file():
            raise SystemExit(f"Missing release file: {name}")
    output = ROOT / "artifacts" / "flask-release.zip"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(ROOT / name, name)
            if name.startswith("static/"):
                bundle.write(ROOT / name, "public/" + name)
    print(output)


if __name__ == "__main__":
    main()
