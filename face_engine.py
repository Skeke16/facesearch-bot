import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np


MODEL_DIR = Path(os.getenv("MODEL_DIR", "./data/models"))
YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def _get_model(filename: str, url: str) -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = MODEL_DIR / filename
    if not target.exists() or target.stat().st_size < 100_000:
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "FaceSearchBot/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if temporary.stat().st_size < 100_000:
                raise RuntimeError(f"Downloaded model is incomplete: {filename}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return str(target)


class FaceEngine:
    """Lightweight OpenCV YuNet + SFace embedding extractor."""

    def __init__(self):
        detector_path = _get_model("face_detection_yunet_2023mar.onnx", YUNET_URL)
        recognizer_path = _get_model("face_recognition_sface_2021dec.onnx", SFACE_URL)
        self.detector = cv2.FaceDetectorYN.create(
            detector_path, "", (320, 320), 0.9, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")

    def embed(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) != 1:
            return None
        aligned = self.recognizer.alignCrop(image, faces[0])
        features = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
        norm = np.linalg.norm(features)
        return None if norm == 0 else features / norm
