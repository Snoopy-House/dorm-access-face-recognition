"""上传照片的解码、人脸检测和模型输入预处理。"""
from typing import Tuple

import cv2
import numpy as np


def decode_image(file_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图片，请使用 JPG 或 PNG 格式")
    return image


def detect_single_face(bgr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """返回 64×64 灰度人脸、标注后的 RGB 图和状态。"""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    annotated = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    if len(faces) == 0:
        return np.empty((0, 0), dtype=np.float32), annotated, "no_face"
    if len(faces) > 1:
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (230, 80, 60), 2)
        return np.empty((0, 0), dtype=np.float32), annotated, "multiple_faces"

    x, y, w, h = faces[0]
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 170, 90), 2)
    margin_x, margin_y = int(w * 0.18), int(h * 0.18)
    x0, y0 = max(0, x - margin_x), max(0, y - margin_y)
    x1 = min(gray.shape[1], x + w + margin_x)
    y1 = min(gray.shape[0], y + h + margin_y)
    crop = gray[y0:y1, x0:x1]
    resized = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized, annotated, "ok"
