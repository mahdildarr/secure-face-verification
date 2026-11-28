import numpy as np
import pytest

from faceauth.metrics import (
    equal_error_rate,
    evaluate_scores,
    far_frr,
    roc_auc,
    threshold_for_far,
)


def test_perfect_separation():
    genuine = np.array([0.8, 0.9, 0.95])
    impostor = np.array([0.1, 0.2, 0.3])
    eer, thr = equal_error_rate(genuine, impostor)
    assert eer == 0.0
    assert 0.3 < thr <= 0.8
    assert roc_auc(genuine, impostor) == 1.0


def test_far_frr_at_threshold():
    genuine = np.array([0.4, 0.6, 0.8, 0.9])
    impostor = np.array([0.1, 0.3, 0.5, 0.7])
    far, frr = far_frr(genuine, impostor, 0.55)
    assert far == pytest.approx(0.25)
    assert frr == pytest.approx(0.25)


def test_eer_on_overlapping_gaussians():
    rng = np.random.default_rng(0)
    genuine = rng.normal(1.0, 1.0, 20000)
    impostor = rng.normal(-1.0, 1.0, 20000)
    eer, thr = equal_error_rate(genuine, impostor)
    # analytic EER for two unit Gaussians 2 sigma apart is Phi(-1) ~= 0.1587
    assert eer == pytest.approx(0.1587, abs=0.01)
    assert thr == pytest.approx(0.0, abs=0.05)


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    genuine = rng.normal(0.5, 1, 300)
    impostor = rng.normal(0, 1, 200)
    expected = np.mean(genuine[:, None] > impostor[None, :]) + 0.5 * np.mean(
        genuine[:, None] == impostor[None, :]
    )
    assert roc_auc(genuine, impostor) == pytest.approx(expected)


def test_threshold_for_far_respects_target():
    rng = np.random.default_rng(2)
    genuine = rng.normal(1, 1, 5000)
    impostor = rng.normal(-1, 1, 5000)
    thr, frr = threshold_for_far(genuine, impostor, 0.01)
    far, frr_check = far_frr(genuine, impostor, thr)
    assert far <= 0.01
    assert frr == pytest.approx(frr_check)


def test_evaluate_requires_both_classes():
    with pytest.raises(ValueError):
        evaluate_scores([0.9], [])
