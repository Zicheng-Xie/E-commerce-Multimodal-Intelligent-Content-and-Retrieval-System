"""Adjust only retained dress supplement scores using frozen verifier outputs."""

from __future__ import annotations

import numpy as np


MAX_DELTA = 0.10
_MIN_SUPPORT = 8
_RIDGE = 0.05
_EPS = 1e-8


def _scores(values, name):
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"{name} must be a vector of finite values in [0, 1]")
    return scores


def _thresholds(values):
    thresholds = _scores(values, "Verifier thresholds")
    if thresholds.shape != (2,) or np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("Expected one strictly interior threshold for each verifier")
    return thresholds


def margin_scores(old_scores, probabilities, thresholds, *, max_delta=MAX_DELTA):
    """Apply a bounded signed adjustment anchored at each frozen verifier cutoff."""
    scores = _scores(old_scores, "Old supplement scores")
    cutoff = _thresholds(thresholds)
    confidence = np.asarray(probabilities, dtype=np.float64)
    if (confidence.shape != (len(scores), 2) or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 1))):
        raise ValueError("Expected two finite probabilities in [0, 1] per supplement")
    if not np.isfinite(max_delta) or not 0 <= max_delta <= 1:
        raise ValueError("Maximum score adjustment must lie in [0, 1]")
    difference = confidence - cutoff
    width = np.where(difference >= 0, 1. - cutoff, cutoff)
    confidence_margin = (difference / width).mean(axis=1)
    return np.clip(scores + max_delta * confidence_margin, 0., 1.)


def _sigmoid(value):
    return 1. / (1. + np.exp(-np.clip(value, -60., 60.)))


def _fit_curve(scores, targets):
    """Fit one monotone sigmoid with soft match targets and slope regularization."""
    support = {
        "rows": len(scores),
        "positive_mass": float(targets.sum()),
        "negative_mass": float((1. - targets).sum()),
    }
    if len(scores) < _MIN_SUPPORT or min(support["positive_mass"], support["negative_mass"]) < 1.:
        return dict(support, status="insufficient_support")
    center = float(scores.mean())
    scale = float(scores.std())
    if scale < _EPS:
        return dict(support, status="constant_scores")
    x = (scores - center) / scale
    if float(x @ targets) <= _EPS:
        return dict(support, status="no_positive_score_slope")
    design = np.column_stack((np.ones(len(x)), x))
    average = targets.mean()
    fitted = np.array([np.log(average / (1. - average)), 0.])
    penalty = np.array([0., _RIDGE])

    def loss(parameters):
        logits = design @ parameters
        return float(np.mean(np.logaddexp(0., logits) - targets * logits)
                     + .5 * np.dot(penalty, parameters ** 2))

    for _ in range(40):
        predictions = _sigmoid(design @ fitted)
        gradient = design.T @ (predictions - targets) / len(x) + penalty * fitted
        variance = predictions * (1. - predictions)
        curvature = (design.T * variance) @ design / len(x) + np.diag(penalty)
        step = np.linalg.solve(curvature, gradient)
        if np.max(np.abs(step)) < _EPS:
            break
        old_loss = loss(fitted)
        for exponent in range(16):
            proposal = fitted - step / 2. ** exponent
            if proposal[1] > 0 and loss(proposal) <= old_loss:
                fitted = proposal
                break
        else:
            break
    if fitted[1] <= _EPS:
        return dict(support, status="no_positive_score_slope")
    return dict(support, status="fitted", intercept=float(fitted[0]), slope=float(fitted[1]),
                center=center, scale=scale, low=float(scores.min()), high=float(scores.max()))


def fit_platt(native_scores, native_targets, supplement_scores, probabilities,
              supplement_targets, thresholds, *, max_delta=MAX_DELTA):
    """Learn a native-score bridge on one disjoint labeled calibration set."""
    native = _scores(native_scores, "Native dress scores")
    adjusted = margin_scores(supplement_scores, probabilities, thresholds, max_delta=max_delta)
    y_native = _scores(native_targets, "Native match quality")
    y_supplement = _scores(supplement_targets, "Supplement match quality")
    if len(native) != len(y_native) or len(adjusted) != len(y_supplement):
        raise ValueError("Each calibration score needs one aligned match-quality target")

    curves = {
        "native": _fit_curve(native, y_native),
        "supplement": _fit_curve(adjusted, y_supplement),
    }
    return dict(schema=1, thresholds=_thresholds(thresholds).tolist(), max_delta=float(max_delta),
                status="fitted" if all(c["status"] == "fitted" for c in curves.values()) else "unavailable",
                **curves)


def platt_scores(old_scores, probabilities, thresholds, calibration):
    """Map supplement confidence to native score coordinates within observed support."""
    old = _scores(old_scores, "Old supplement scores")
    if calibration["schema"] != 1 or _thresholds(thresholds).tolist() != calibration["thresholds"]:
        raise ValueError("Calibration does not match the frozen verifier cutoffs")
    cap = calibration["max_delta"]
    adjusted = margin_scores(old, probabilities, thresholds, max_delta=cap)
    if calibration["status"] == "unavailable":
        return old.copy()
    if calibration["status"] != "fitted":
        raise ValueError("Unknown calibration status")
    native = calibration["native"]
    supplement = calibration["supplement"]
    logits = supplement["intercept"] + supplement["slope"] * (
        (adjusted - supplement["center"]) / supplement["scale"]
    )
    native_score = native["center"] + native["scale"] * (logits - native["intercept"]) / native["slope"]
    lower = np.maximum(old - cap, native["low"])
    upper = np.minimum(old + cap, native["high"])
    supported = ((adjusted >= supplement["low"]) & (adjusted <= supplement["high"]) & (lower <= upper))
    return np.where(supported, np.clip(native_score, lower, upper), old)
