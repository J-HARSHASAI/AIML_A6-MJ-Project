"""Preprocess both eyes with an optional LAB CLAHE step."""
import cv2
import numpy as np


def preprocess(rgb, size=512, use_clahe=True):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No visible fundus field detected.")
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.10 * gray.size:
        raise ValueError("Visible field is too small; inspect this eye manually.")
    field = cv2.drawContours(np.zeros_like(mask), [largest], -1, 1, thickness=cv2.FILLED)
    x, y, w, h = cv2.boundingRect(largest)
    crop = rgb[y:y+h, x:x+w].copy()
    if use_clahe:
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        crop = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    crop[field[y:y+h, x:x+w] == 0] = 0
    side = max(w, h)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    row, col = (side - h) // 2, (side - w) // 2
    canvas[row:row+h, col:col+w] = crop
    method = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=method)


def augment_pair(left, right, rng):
    angle = rng.uniform(-10, 10)
    gain = rng.uniform(0.9, 1.1)

    def transform(image):
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
        rotated = cv2.warpAffine(image, matrix, (w, h))
        return np.clip(rotated.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    return transform(left), transform(right)
