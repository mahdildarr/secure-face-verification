"""Download the YuNet and SFace ONNX models from the OpenCV model zoo."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

TARGET = Path(__file__).resolve().parents[1] / "models"


def main() -> int:
    TARGET.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        path = TARGET / name
        if path.exists() and path.stat().st_size > 100_000:
            print(f"ok      {name}")
            continue
        print(f"fetch   {name}")
        urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(f"saved   {name} ({path.stat().st_size // 1024} KB, sha256 {digest}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
