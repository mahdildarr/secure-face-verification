"""Generate visual output from a folder of photos.

Images should be named <person>_<n>.jpg, e.g. sule_1.jpg, sule_2.jpg, ali_1.jpg.
The script writes two figures:

  docs/demo_detection.png    detected faces with boxes, landmarks and yaw
  docs/similarity_matrix.png pairwise cosine similarity, same-person pairs outlined

  python scripts/demo_visual.py --images path/to/photos
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faceauth.cli import DEFAULT_THRESHOLD  # noqa: E402
from faceauth.liveness import classify_pose, yaw_ratio  # noqa: E402
from faceauth.pipeline import FacePipeline, cosine_similarity, load_image  # noqa: E402

LANDMARK_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]


def annotate(image: np.ndarray, face) -> np.ndarray:
    out = image.copy()
    x, y, w, h = face.box
    thickness = max(2, int(round(w / 80)))
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), thickness)
    for (lx, ly), color in zip(face.landmarks, LANDMARK_COLORS):
        cv2.circle(out, (int(lx), int(ly)), thickness + 2, color, -1)
    ratio = yaw_ratio(face.landmarks)
    pose = classify_pose(ratio)
    label = f"{face.score:.2f}  yaw={ratio:+.2f} {pose.value if pose else '?'}"
    scale = max(0.5, w / 250)
    cv2.putText(out, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 200, 255), thickness)
    pad = int(0.6 * max(w, h))
    y0, y1 = max(0, y - pad), min(out.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(out.shape[1], x + w + pad)
    return out[y0:y1, x0:x1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", default=str(ROOT / "docs"))
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) < 2:
        print("need at least two images")
        return 1

    pipe = FacePipeline()
    names, embeddings, crops = [], [], []
    for path in paths:
        image = load_image(path)
        face = pipe.largest_face(image)
        if face is None:
            print(f"skip {path.name}: no face")
            continue
        names.append(path.stem)
        embeddings.append(pipe.embed(image, face))
        crops.append(cv2.cvtColor(annotate(image, face), cv2.COLOR_BGR2RGB))

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    cols = min(4, len(crops))
    rows = math.ceil(len(crops) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, crop, name in zip(axes.flat, crops, names):
        ax.imshow(crop)
        ax.set_title(name, fontsize=10)
    fig.suptitle("YuNet detection: box, 5 landmarks, detector score, estimated head yaw")
    fig.tight_layout()
    fig.savefig(out / "demo_detection.png", dpi=130)
    plt.close(fig)

    n = len(embeddings)
    sim = np.array([[cosine_similarity(embeddings[i], embeddings[j]) for j in range(n)] for i in range(n)])
    person = [name.rsplit("_", 1)[0] for name in names]
    fig, ax = plt.subplots(figsize=(1.0 * n + 3, 1.0 * n + 2))
    im = ax.imshow(sim, vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    for i in range(n):
        for j in range(n):
            accepted = sim[i, j] >= DEFAULT_THRESHOLD
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                    color="black" if sim[i, j] > 0.6 else "white", fontsize=9,
                    fontweight="bold" if accepted else "normal")
            if i != j and person[i] == person[j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", lw=2))
    fig.colorbar(im, ax=ax, label="cosine similarity")
    ax.set_title(f"SFace cosine similarity\nbold = accepted (threshold {DEFAULT_THRESHOLD}), red = same person", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "similarity_matrix.png", dpi=130)
    plt.close(fig)

    print(f"saved {out / 'demo_detection.png'} and {out / 'similarity_matrix.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
