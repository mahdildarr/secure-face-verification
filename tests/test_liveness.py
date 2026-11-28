import random

import numpy as np

from faceauth.liveness import LivenessChallenge, Pose, classify_pose, yaw_ratio


def face(nose_shift: float) -> np.ndarray:
    """Synthetic YuNet landmarks: eyes 60 px apart, nose shifted horizontally."""
    return np.array(
        [[100, 100], [160, 100], [130 + nose_shift, 130], [110, 160], [150, 160]],
        dtype=np.float32,
    )


def test_yaw_ratio_sign_and_scale():
    assert yaw_ratio(face(0)) == 0.0
    assert yaw_ratio(face(15)) == 0.25
    # doubling the face size keeps the ratio
    assert yaw_ratio(face(15) * 2) == 0.25


def test_classify_pose():
    assert classify_pose(0.0) == Pose.CENTER
    assert classify_pose(0.3) == Pose.LEFT
    assert classify_pose(-0.3) == Pose.RIGHT
    assert classify_pose(0.12) is None


def _feed(challenge, frames, start=0.0, dt=0.1):
    t = start
    for lm in frames:
        challenge.update(lm, now=t)
        t += dt


def test_challenge_passes_with_correct_sequence():
    c = LivenessChallenge(steps=[Pose.LEFT, Pose.CENTER, Pose.RIGHT], mirrored=False, _started=0.0)
    _feed(c, [face(20)] * 3 + [face(0)] * 3 + [face(-20)] * 3)
    assert c.passed


def test_static_photo_never_passes():
    c = LivenessChallenge(steps=[Pose.LEFT, Pose.RIGHT], mirrored=False, timeout_s=5, _started=0.0)
    _feed(c, [face(0)] * 100)
    assert not c.passed
    assert c.failed_reason == "timeout"


def test_brief_glitch_does_not_count():
    c = LivenessChallenge(steps=[Pose.LEFT], hold_frames=3, mirrored=False, _started=0.0)
    _feed(c, [face(20), face(20), face(0), face(20), face(20)])
    assert not c.done
    _feed(c, [face(20)], start=0.6)
    assert c.passed


def test_mirrored_preview_flips_direction():
    c = LivenessChallenge(steps=[Pose.LEFT], mirrored=True, _started=0.0)
    _feed(c, [face(-20)] * 3)
    assert c.passed


def test_random_challenge_has_no_repeats():
    for seed in range(50):
        c = LivenessChallenge.random(length=4, rng=random.Random(seed))
        assert all(a != b for a, b in zip(c.steps, c.steps[1:]))
