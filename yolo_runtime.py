"""Shared YOLO box decoding and feature extraction for evaluation and Flask."""

import cv2
import numpy as np

from vision import cnn_input, features, locate

SIZE = 320
CONFIDENCE = 0.25
EMBEDDER_FILES = {"random_forest": None, "mobilenet": "quality-embedding.onnx",
                  "resnet50": "resnet50-embedding.onnx"}


def boxes(net, rgb, confidence=CONFIDENCE, *, with_scores=False, size=SIZE):
    _, deviations = cv2.meanStdDev(rgb)
    if float(deviations.max()) < 2.0:
        return []
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (size - w) // 2, (size - h) // 2
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    padded[y:y+h, x:x+w] = cv2.resize(rgb, (w, h))
    net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255, (size, size)))
    output = net.forward()[0].T
    found, scores = [], []
    for cx, cy, bw, bh, score in output[output[:, 4] >= confidence]:
        left = max(0, round((cx - bw / 2 - x) / scale))
        top = max(0, round((cy - bh / 2 - y) / scale))
        right = min(width, round((cx + bw / 2 - x) / scale))
        bottom = min(height, round((cy + bh / 2 - y) / scale))
        if right - left >= 5 and bottom - top >= 5:
            found.append((left, top, right - left, bottom - top))
            scores.append(float(score))
    keep = cv2.dnn.NMSBoxes(found, scores, confidence, 0.45)
    if with_scores:
        return [(found[int(i)], scores[int(i)]) for i in keep]
    return [found[int(i)] for i in keep]


def representation(rgb, box, backbone, embedder=None):
    x, y, w, h = box
    if backbone != "random_forest":
        embedder.setInput(cnn_input(rgb, (box, None))[None])
        return embedder.forward().ravel().copy()
    left, top = max(0, x - w // 5), max(0, y - h // 5)
    crop = rgb[top:y+h+h//5, left:x+w+w//5]
    local = locate(crop)
    if local:
        candidate = max(local, key=lambda item: cv2.contourArea(item[1]))
        return features(crop, candidate)
    contour = np.array([[[x, y]], [[x+w-1, y]], [[x+w-1, y+h-1]], [[x, y+h-1]]], np.int32)
    return features(rgb, (box, contour))
