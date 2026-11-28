"""Benchmark verification accuracy on the LFW pairs protocol.

Downloads LFW through scikit-learn (about 200 MB on first run), embeds every
pair with the pipeline and reports EER, AUC and FRR at a fixed FAR. It also
saves a DET curve and the score distributions to results/.

  python scripts/evaluate_lfw.py --subset test --target-far 0.001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_pairs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faceauth.metrics import det_curve, evaluate_scores  # noqa: E402
from faceauth.pipeline import FacePipeline, cosine_similarity  # noqa: E402


def to_bgr(img: np.ndarray) -> np.ndarray:
    img = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    # LFW crops are small; upscale so the detector sees a reasonable face size
    return cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="test", choices=["train", "test", "10_folds"])
    parser.add_argument("--target-far", type=float, default=1e-3)
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()

    data = fetch_lfw_pairs(subset=args.subset, color=True, resize=1.0, funneled=True)
    pipe = FacePipeline(score_threshold=0.6)

    genuine, impostor, skipped = [], [], 0
    for (a, b), label in zip(data.pairs, data.target):
        try:
            score = cosine_similarity(pipe.embed_image(to_bgr(a)), pipe.embed_image(to_bgr(b)))
        except ValueError:
            skipped += 1
            continue
        (genuine if label == 1 else impostor).append(score)

    report = evaluate_scores(genuine, impostor, target_far=args.target_far)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    summary = {**report.to_dict(), "skipped_pairs_no_face": skipped, "subset": args.subset}
    (out / "lfw_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    _, far, frr = det_curve(np.array(genuine), np.array(impostor))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.hist(genuine, bins=50, alpha=0.6, label="genuine")
    ax1.hist(impostor, bins=50, alpha=0.6, label="impostor")
    ax1.axvline(report.eer_threshold, color="k", linestyle="--", label="EER threshold")
    ax1.set_xlabel("cosine similarity")
    ax1.set_title("Score distributions")
    ax1.legend()
    mask = (far > 0) & (frr > 0)
    ax2.loglog(far[mask], frr[mask])
    ax2.set_xlabel("FAR")
    ax2.set_ylabel("FRR")
    ax2.set_title(f"DET curve (EER = {report.eer:.2%})")
    ax2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "lfw_det.png", dpi=150)
    print(f"saved {out / 'lfw_report.json'} and {out / 'lfw_det.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
