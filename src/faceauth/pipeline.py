"""Face detection, alignment and embedding.

Detection uses YuNet and recognition uses SFace, both from the OpenCV model zoo.
SFace produces a 128-d embedding; two embeddings are compared with cosine
similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"

try:  # silence backend info messages from the DNN module
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


@dataclass(frozen=True)
class FaceResult:
    """A single detected face.

    box: (x, y, w, h) in pixels.
    landmarks: 5x2 array in the YuNet order:
        right eye, left eye, nose tip, right mouth corner, left mouth corner
        (right/left from the subject's point of view).
    score: detector confidence in [0, 1].
    raw: the original 15-value YuNet row, needed for SFace alignment.
    """

    box: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float
    raw: np.ndarray

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


class FacePipeline:
    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        score_threshold: float = 0.8,
        nms_threshold: float = 0.3,
    ) -> None:
        model_dir = Path(model_dir)
        det_path = model_dir / DETECTOR_FILE
        rec_path = model_dir / RECOGNIZER_FILE
        for path in (det_path, rec_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Model not found: {path}. Run `python scripts/download_models.py` first."
                )
        self._detector = cv2.FaceDetectorYN.create(
            str(det_path), "", (320, 320), score_threshold, nms_threshold, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    def detect(self, image: np.ndarray) -> list[FaceResult]:
        if image is None or image.size == 0:
            raise ValueError("Empty image")
        h, w = image.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(image)
        if faces is None:
            return []
        results = []
        for row in faces:
            x, y, bw, bh = (int(v) for v in row[:4])
            results.append(
                FaceResult(
                    box=(x, y, bw, bh),
                    landmarks=row[4:14].reshape(5, 2).astype(np.float32),
                    score=float(row[14]),
                    raw=row.copy(),
                )
            )
        results.sort(key=lambda f: f.area, reverse=True)
        return results

    def largest_face(self, image: np.ndarray) -> FaceResult | None:
        faces = self.detect(image)
        return faces[0] if faces else None

    def embed(self, image: np.ndarray, face: FaceResult) -> np.ndarray:
        aligned = self._recognizer.alignCrop(image, face.raw)
        feature = self._recognizer.feature(aligned).flatten().astype(np.float32)
        return feature / (np.linalg.norm(feature) + 1e-12)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        face = self.largest_face(image)
        if face is None:
            raise ValueError("No face detected")
        return self.embed(image, face)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b))


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image
