"""Lightweight screening pipeline for paddy on a light, neutral background."""

import cv2
import numpy as np
from PIL import Image


def locate(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (5, 43, 30), (45, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not max(35, height * width * 0.00005) <= area <= height * width * 0.65:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 5:
            continue
        candidates.append(((x, y, w, h), contour))
    return sorted(candidates, key=lambda item: (item[0][1], item[0][0]))


def features(image, candidate):
    (x, y, w, h), contour = candidate
    crop = image[y:y+h, x:x+w]
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour - np.array([x, y], dtype=np.int32)], -1, 255, -1)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[mask > 0]
    short, long = sorted(cv2.minAreaRect(contour)[1])
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.contourArea(cv2.convexHull(contour))
    shape = [short / max(long, 1), area / max(short * long, 1),
             area / max(hull, 1), 4 * np.pi * area / max(perimeter ** 2, 1)]
    color = np.percentile(lab, (10, 25, 50, 75, 90), axis=0).ravel()
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    detail = cv2.Laplacian(gray, cv2.CV_32F)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    return [*shape, *color, float(detail[inner].std()) if inner.any() else 0.0]


def prepare(picture):
    picture.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    return np.array(picture.convert("RGB"))


def balance_light_background(image):
    """Correct strong color casts when the light backdrop fills the border."""
    height, width = image.shape[:2]
    edge = max(1, min(20, width // 12, height // 12))
    border = np.concatenate((
        image[:edge:2, ::2].reshape(-1, 3),
        image[-edge::2, ::2].reshape(-1, 3),
        image[::2, :edge:2].reshape(-1, 3),
        image[::2, -edge::2].reshape(-1, 3),
    ))
    color = np.median(border, axis=0)
    if color.min() < 85:
        return image
    ratio = color.max() / color.min()
    if not 1.12 <= ratio <= 1.45:
        return image
    gains = np.clip(color.mean() / color, 0.8, 1.25).astype(np.float32)
    return np.clip(image * gains, 0, 255).astype(np.uint8)


def brighten_dim_background(image):
    border = np.concatenate((
        image[::12, 0], image[::12, -1], image[0, ::12], image[-1, ::12],
    ))
    channels = np.median(border, axis=0)
    level = channels.mean()
    if not 85 <= level < 135 or channels.min() < 1:
        return image
    if channels.max() / channels.min() > 1.1:
        return image
    return cv2.convertScaleAbs(image, alpha=min(1.55, 170 / level))


def cnn_input(image, candidate):
    from PIL import ImageOps

    x, y, w, h = candidate[0]
    crop = Image.fromarray(image[y:y+h, x:x+w])
    crop = ImageOps.pad(crop, (160, 160), color=(225, 225, 225))
    pixels = np.asarray(crop, dtype=np.float32) / np.float32(255)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1))
