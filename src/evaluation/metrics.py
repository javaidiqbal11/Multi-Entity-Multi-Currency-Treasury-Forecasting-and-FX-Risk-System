"""
Evaluation metrics for financial time-series forecasting.

Includes:
- Point-forecast metrics: MAE, RMSE, MAPE, MdAPE, directional accuracy
- Interval metrics: coverage, Winkler score, interval sharpness
- Financial metrics: max drawdown of forecast error

Design choice: All functions accept numpy arrays for speed and composability.
"""

import numpy as np
from typing import Dict, Optional


# ===================================================================
# Point-forecast metrics
# ===================================================================

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error — interpretable, robust to outliers."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error — penalizes large errors heavily.
    Preferred when big misses are costly (e.g. liquidity shortfall)."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """Mean Absolute Percentage Error — scale-independent, good for
    cross-entity comparison.  Undefined when actuals ≈ 0."""
    mask = np.abs(y_true) > epsilon
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mdape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """Median Absolute Percentage Error — robust to extreme single errors."""
    mask = np.abs(y_true) > epsilon
    if mask.sum() == 0:
        return float("nan")
    return float(np.median(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """% of periods where predicted direction matches actual.
    Critical for timing hedge entry/exit decisions."""
    if len(y_true) < 2:
        return float("nan")
    actual_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return float(np.mean(actual_dir == pred_dir) * 100)


# ===================================================================
# Interval / probabilistic metrics
# ===================================================================

def coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """% of actuals falling within the prediction interval.
    Target: should be close to the nominal confidence level."""
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside) * 100)


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """
    Winkler score — combines interval sharpness with coverage penalty.
    Lower is better.  Penalizes both too-wide intervals and misses.
    """
    width = upper - lower
    score = width.copy()

    below = y_true < lower
    above = y_true > upper

    score[below] += (2 / alpha) * (lower[below] - y_true[below])
    score[above] += (2 / alpha) * (y_true[above] - upper[above])

    return float(np.mean(score))


def interval_sharpness(lower: np.ndarray, upper: np.ndarray) -> float:
    """Average width of prediction interval — narrower = sharper."""
    return float(np.mean(upper - lower))


# ===================================================================
# Compute all metrics at once
# ===================================================================

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_95: Optional[np.ndarray] = None,
    upper_95: Optional[np.ndarray] = None,
    lower_80: Optional[np.ndarray] = None,
    upper_80: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute all metrics and return as a flat dict."""
    metrics = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "mdape": mdape(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }

    if lower_95 is not None and upper_95 is not None:
        metrics["coverage_95"] = coverage(y_true, lower_95, upper_95)
        metrics["winkler_95"] = winkler_score(y_true, lower_95, upper_95, alpha=0.05)
        metrics["sharpness_95"] = interval_sharpness(lower_95, upper_95)

    if lower_80 is not None and upper_80 is not None:
        metrics["coverage_80"] = coverage(y_true, lower_80, upper_80)
        metrics["winkler_80"] = winkler_score(y_true, lower_80, upper_80, alpha=0.20)
        metrics["sharpness_80"] = interval_sharpness(lower_80, upper_80)

    return metrics
