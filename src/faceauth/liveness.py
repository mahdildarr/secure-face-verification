"""Challenge-response liveness check.

A printed photo or a replayed video cannot react to a random instruction.
The system asks the user to turn their head in a randomly chosen sequence
(e.g. LEFT, CENTER, RIGHT) within a time limit and checks each step from the
five facial landmarks returned by the detector.

Head yaw is estimated without a 3D model: when the head turns, the nose tip
moves horizontally relative to the midpoint between the eyes. The offset is
normalised by the inter-ocular distance so it does not depend on how far the
user is from the camera.

This is a lightweight defence against basic presentation attacks (photo,
static screen). It does not stop 3D masks or deepfake video injection; see the
threat model in the README.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Pose(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    CENTER = "CENTER"


def yaw_ratio(landmarks: np.ndarray) -> float:
    """Signed horizontal nose offset, in units of inter-ocular distance.

    landmarks: 5x2 array, YuNet order (right eye, left eye, nose, ...).
    In image coordinates the subject's right eye is on the image's left.
    Positive value: nose shifted toward the image's right, i.e. the subject
    turned to their own left.
    """
    right_eye, left_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_mid = (right_eye + left_eye) / 2.0
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 1e-6:
        return 0.0
    return float((nose[0] - eye_mid[0]) / eye_dist)


def classify_pose(ratio: float, turn_threshold: float = 0.18, center_threshold: float = 0.08) -> Pose | None:
    if ratio >= turn_threshold:
        return Pose.LEFT
    if ratio <= -turn_threshold:
        return Pose.RIGHT
    if abs(ratio) <= center_threshold:
        return Pose.CENTER
    return None  # in between: ambiguous, ignore this frame


@dataclass
class LivenessChallenge:
    """Stateful checker fed one frame at a time."""

    steps: list[Pose]
    timeout_s: float = 10.0
    hold_frames: int = 3
    mirrored: bool = True  # webcam previews are usually mirrored
    _index: int = 0
    _streak: int = 0
    _started: float = field(default_factory=time.monotonic)
    failed_reason: str | None = None

    @classmethod
    def random(cls, length: int = 3, rng: random.Random | None = None, **kwargs) -> "LivenessChallenge":
        rng = rng or random.SystemRandom()
        steps: list[Pose] = []
        options = [Pose.LEFT, Pose.RIGHT, Pose.CENTER]
        while len(steps) < length:
            pose = rng.choice(options)
            if steps and steps[-1] == pose:
                continue
            steps.append(pose)
        return cls(steps=steps, **kwargs)

    @property
    def done(self) -> bool:
        return self._index >= len(self.steps)

    @property
    def passed(self) -> bool:
        return self.done and self.failed_reason is None

    @property
    def current(self) -> Pose | None:
        return None if self.done else self.steps[self._index]

    def update(self, landmarks: np.ndarray | None, now: float | None = None) -> None:
        if self.done or self.failed_reason:
            return
        now = time.monotonic() if now is None else now
        if now - self._started > self.timeout_s:
            self.failed_reason = "timeout"
            return
        if landmarks is None:
            self._streak = 0
            return
        ratio = yaw_ratio(landmarks)
        if self.mirrored:
            ratio = -ratio
        pose = classify_pose(ratio)
        if pose == self.current:
            self._streak += 1
            if self._streak >= self.hold_frames:
                self._index += 1
                self._streak = 0
        else:
            self._streak = 0
