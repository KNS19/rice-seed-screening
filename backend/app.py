import io
import json
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

from vision import balance_light_background, brighten_dim_background, cnn_input, features, locate, prepare
from yolo_runtime import CONFIDENCE, EMBEDDER_FILES, boxes, representation

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT.parent / "frontend"
MODEL = ROOT / "artifacts" / "screening.joblib"
QUALITY = ROOT / "artifacts" / "quality.joblib"
EMBEDDER = ROOT / "artifacts" / "quality-embedding.onnx"
MODEL_FILES = (MODEL, QUALITY, EMBEDDER)
YOLO_MODEL = ROOT / "artifacts/yolo-rice.onnx"
BATCH_MODEL = ROOT / "artifacts/yolo-batch.onnx"
BATCH_CONFIG = ROOT / "artifacts/yolo-batch-config.json"
YOLO_CLASSIFIER = ROOT / "artifacts/yolo-classifier.joblib"
EMBED_LOCK = Lock()
CLASSIFICATION_THRESHOLD = 0.70
cv2.setNumThreads(1)
# On Vercel the frontend is served as static files; locally and in Docker Flask serves it too.
app = Flask(__name__, static_folder=str(FRONTEND), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
app.config["BALANCE_LIGHT_BACKGROUND"] = True
app.config["RECOVER_DIM_BACKGROUND"] = True
app.config["SCREEN_PIPELINE"] = "yolo"


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL)["variety"], joblib.load(QUALITY), cv2.dnn.readNetFromONNX(str(EMBEDDER))


@lru_cache(maxsize=1)
def load_yolo():
    config = joblib.load(YOLO_CLASSIFIER)
    name = config["backbone"]
    path = EMBEDDER_FILES[name]
    encoder = cv2.dnn.readNetFromONNX(str(ROOT / "artifacts" / path)) if path else None
    detector = cv2.dnn.readNetFromONNX(str(YOLO_MODEL))
    return detector, name, encoder, config["classifiers"], config.get("confidence", CONFIDENCE)


@lru_cache(maxsize=1)
def load_batch_detector():
    config = json.loads(BATCH_CONFIG.read_text(encoding="utf8"))
    return cv2.dnn.readNetFromONNX(str(BATCH_MODEL)), config["size"], config["confidence"]


def model_ready():
    if app.config["SCREEN_PIPELINE"] == "legacy":
        return all(path.is_file() for path in MODEL_FILES)
    if not YOLO_MODEL.is_file() or not YOLO_CLASSIFIER.is_file():
        return False
    try:
        load_yolo()
    except (OSError, cv2.error):
        return False
    return True


def predictions(grains, task, classifier, matrix):
    for grain, probabilities in zip(grains, classifier.predict_proba(matrix)):
        best = probabilities.argmax()
        score = float(probabilities[best])
        grain[task] = str(classifier.classes_[best]) if score >= CLASSIFICATION_THRESHOLD else "uncertain"


@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/scan")
def scan():
    return send_from_directory(FRONTEND, "scan.html")


@app.get("/health")
def health():
    ready = model_ready()
    return jsonify(model_present=ready), 200 if ready else 503


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="ภาพใหญ่เกิน 4 MB กรุณาลองเลือกรูปใหม่"), 413


@app.post("/api/screen")
def screen():
    started = time.perf_counter()
    mode = request.form.get("mode", "single")
    if mode not in ("single", "batch"):
        return jsonify(error="ไม่รู้จักโหมดตรวจภาพ"), 400
    upload = request.files.get("photo")
    if not upload:
        return jsonify(error="กรุณาเลือกภาพข้าวเปลือก"), 400
    try:
        with Image.open(io.BytesIO(upload.read()), formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width * source.height > 16_000_000:
                return jsonify(error="ความละเอียดของภาพสูงเกินไป"), 413
            image = prepare(ImageOps.exif_transpose(source))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="เปิดภาพไม่ได้ กรุณาเลือกไฟล์ JPEG, PNG หรือ WebP"), 400
    if not model_ready():
        return jsonify(error="ระบบกำลังรอโมเดลที่ผ่านการฝึก"), 503
    if app.config["BALANCE_LIGHT_BACKGROUND"]:
        image = balance_light_background(image)
    if app.config["RECOVER_DIM_BACKGROUND"]:
        image = brighten_dim_background(image)
    legacy = app.config["SCREEN_PIPELINE"] == "legacy"
    if legacy:
        candidates = locate(image)
        found = [box for box, _ in candidates]
    else:
        detector, backbone, embedder, classifiers, confidence = load_yolo()
        if mode == "batch":
            try:
                detector, size, confidence = load_batch_detector()
            except (OSError, cv2.error):
                return jsonify(error="โหมดหลายเมล็ดยังไม่พร้อมใช้งาน"), 503
        else:
            size = 320
        with EMBED_LOCK:
            found = boxes(detector, image, confidence, size=size)
    if mode == "batch":
        found.sort(key=lambda box: ((box[1] + box[3] / 2) // max(1, image.shape[0] / 12), box[0]))
    if len(found) > 80:
        return jsonify(error="พบวัตถุมากเกินไป ลองลดจำนวนเมล็ดแล้วถ่ายใหม่"), 422
    height, width = image.shape[:2]
    grains = [{"box": [x/width, y/height, w/width, h/height]}
              for x, y, w, h in found]
    if grains and legacy:
        matrix = [features(image, candidate) for candidate in candidates]
        variety, quality, net = load_model()
        embeddings = []
        for candidate in candidates:
            tensor = cnn_input(image, candidate)
            with EMBED_LOCK:
                net.setInput(tensor[None, ...])
                embeddings.append(net.forward().ravel())
        predictions(grains, "variety", variety, matrix)
        predictions(grains, "quality", quality, np.c_[embeddings, matrix])
    elif grains:
        with EMBED_LOCK:
            matrix = [representation(image, box, backbone, embedder) for box in found]
        for task, classifier in classifiers.items():
            predictions(grains, task, classifier, matrix)
    return jsonify(grains=grains, mode=mode, elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
