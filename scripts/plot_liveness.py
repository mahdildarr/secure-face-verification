"""Visualise the liveness challenge on a simulated head-turn sequence.

A genuine user follows the prompts LEFT -> CENTER -> RIGHT. A printed photo
held in front of the camera produces an almost constant yaw with small hand
shake. Both traces are fed through the same LivenessChallenge state machine.

  python scripts/plot_liveness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faceauth.liveness import LivenessChallenge, Pose  # noqa: E402

FPS = 15
EYE_DIST = 60.0


def landmarks_for_yaw(ratio: float) -> np.ndarray:
    nose_x = 130 + ratio * EYE_DIST
    return np.array([[100, 100], [160, 100], [nose_x, 130], [110, 160], [150, 160]], dtype=np.float32)


def genuine_trace(rng) -> np.ndarray:
    keyframes = [(0.0, 0.0), (0.6, 0.0), (1.4, 0.32), (2.4, 0.30), (3.2, 0.0), (4.0, 0.0), (4.8, -0.34), (6.0, -0.33)]
    t = np.arange(0, 6.0, 1 / FPS)
    kt, ky = zip(*keyframes)
    return np.interp(t, kt, ky) + rng.normal(0, 0.02, t.size)


def photo_trace(rng) -> np.ndarray:
    t = np.arange(0, 6.0, 1 / FPS)
    return 0.03 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, 0.015, t.size)


def run(trace: np.ndarray, steps):
    c = LivenessChallenge(steps=list(steps), mirrored=False, timeout_s=5.0, _started=0.0)
    completed = []
    for i, ratio in enumerate(trace):
        before = c.current
        c.update(landmarks_for_yaw(ratio), now=i / FPS)
        if before is not None and c.current != before:
            completed.append((i / FPS, before))
    return c, completed


def main() -> int:
    rng = np.random.default_rng(7)
    steps = [Pose.LEFT, Pose.CENTER, Pose.RIGHT]
    traces = {"Live user following prompts": genuine_trace(rng), "Printed photo (hand shake only)": photo_trace(rng)}

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, (title, trace) in zip(axes, traces.items()):
        challenge, completed = run(trace, steps)
        t = np.arange(trace.size) / FPS
        ax.plot(t, trace, lw=1.5, label="yaw ratio")
        ax.axhspan(0.18, 0.5, color="tab:green", alpha=0.08)
        ax.axhspan(-0.5, -0.18, color="tab:orange", alpha=0.08)
        ax.axhspan(-0.08, 0.08, color="tab:blue", alpha=0.08)
        ax.text(0.05, 0.40, "LEFT zone", fontsize=8)
        ax.text(0.05, -0.40, "RIGHT zone", fontsize=8)
        ax.text(0.05, 0.01, "CENTER zone", fontsize=8)
        for when, pose in completed:
            ax.axvline(when, color="k", ls=":", lw=1)
            ax.text(when, 0.44, f" {pose.value} ok", fontsize=8)
        verdict = "PASS" if challenge.passed else f"FAIL ({challenge.failed_reason})"
        ax.set_title(f"{title}: {verdict}")
        ax.set_ylim(-0.5, 0.5)
        ax.set_ylabel("nose offset / eye distance")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Challenge-response liveness, prompt sequence LEFT -> CENTER -> RIGHT (simulated landmarks)")
    fig.tight_layout()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "liveness_simulation.png", dpi=130)
    print(f"saved {out / 'liveness_simulation.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
