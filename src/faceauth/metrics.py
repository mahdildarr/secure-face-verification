"""Biometric verification metrics.

Terminology follows ISO/IEC 19795-1:
  FAR (false accept rate)  - share of impostor attempts accepted
  FRR (false reject rate)  - share of genuine attempts rejected
  EER (equal error rate)   - operating point where FAR == FRR

A higher score means "more likely the same person". A comparison is accepted
when score >= threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class VerificationReport:
    n_genuine: int
    n_impostor: int
    eer: float
    eer_threshold: float
    threshold_at_target_far: float
    frr_at_target_far: float
    target_far: float
    auc: float

    def to_dict(self) -> dict:
        return asdict(self)


def far_frr(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[float, float]:
    far = float(np.mean(impostor >= threshold)) if impostor.size else 0.0
    frr = float(np.mean(genuine < threshold)) if genuine.size else 0.0
    return far, frr


def det_curve(genuine: np.ndarray, impostor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (thresholds, far, frr) evaluated at every distinct score."""
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    thresholds = np.unique(np.concatenate([genuine, impostor, [np.inf]]))
    g_sorted = np.sort(genuine)
    i_sorted = np.sort(impostor)
    # count of scores strictly below each threshold
    g_below = np.searchsorted(g_sorted, thresholds, side="left")
    i_below = np.searchsorted(i_sorted, thresholds, side="left")
    frr = g_below / max(len(genuine), 1)
    far = 1.0 - i_below / max(len(impostor), 1)
    return thresholds, far, frr


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    thresholds, far, frr = det_curve(genuine, impostor)
    idx = int(np.argmin(np.abs(far - frr)))
    return float((far[idx] + frr[idx]) / 2.0), float(thresholds[idx])


def threshold_for_far(genuine: np.ndarray, impostor: np.ndarray, target_far: float) -> tuple[float, float]:
    """Lowest threshold whose FAR does not exceed target_far, and the FRR there."""
    thresholds, far, frr = det_curve(genuine, impostor)
    ok = np.where(far <= target_far)[0]
    idx = int(ok[0])  # thresholds are ascending, FAR is non-increasing
    return float(thresholds[idx]), float(frr[idx])


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Probability that a random genuine score beats a random impostor score."""
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    scores = np.concatenate([genuine, impostor])
    ranks = _average_ranks(scores)
    rank_sum = ranks[: len(genuine)].sum()
    n_g, n_i = len(genuine), len(impostor)
    return float((rank_sum - n_g * (n_g + 1) / 2.0) / (n_g * n_i))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def evaluate_scores(genuine, impostor, target_far: float = 1e-3) -> VerificationReport:
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("Need at least one genuine and one impostor score")
    eer, eer_thr = equal_error_rate(genuine, impostor)
    thr, frr = threshold_for_far(genuine, impostor, target_far)
    return VerificationReport(
        n_genuine=int(genuine.size),
        n_impostor=int(impostor.size),
        eer=eer,
        eer_threshold=eer_thr,
        threshold_at_target_far=thr,
        frr_at_target_far=frr,
        target_far=target_far,
        auc=roc_auc(genuine, impostor),
    )
