"""
Model & data monitoring module.

Implements:
- Population Stability Index (PSI) for feature/data drift
- Kolmogorov-Smirnov test for distribution shift
- Performance degradation tracking
- Retraining trigger logic

Why monitoring matters: In production, models decay silently.  FX regimes
shift, client payment patterns change, and macro conditions evolve.
Without monitoring, you discover degradation only when the CFO complains
about hedge losses — by then it's too late.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger


# ===================================================================
# Population Stability Index (PSI)
# ===================================================================

def calculate_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index — measures shift between two distributions.

    Interpretation:
        PSI < 0.10 → No significant shift
        0.10 ≤ PSI < 0.20 → Moderate shift, investigate
        PSI ≥ 0.20 → Significant shift, retrain

    Uses equal-frequency binning on the reference distribution.
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]

    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Create bins from reference distribution
    breakpoints = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current, bins=breakpoints)[0]

    # Convert to proportions with smoothing
    eps = 1e-6
    ref_pct = ref_counts / ref_counts.sum() + eps
    cur_pct = cur_counts / cur_counts.sum() + eps

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def calculate_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: List[str],
    psi_threshold: float = 0.20,
) -> pd.DataFrame:
    """
    Calculate PSI for each feature and flag drifted ones.
    """
    results = []
    for col in feature_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref = reference_df[col].values.astype(float)
        cur = current_df[col].values.astype(float)
        psi_val = calculate_psi(ref, cur)
        results.append({
            "feature": col,
            "psi": round(psi_val, 4),
            "drifted": psi_val >= psi_threshold,
            "severity": (
                "none" if psi_val < 0.10
                else "moderate" if psi_val < 0.20
                else "severe"
            ),
        })

    df = pd.DataFrame(results).sort_values("psi", ascending=False)
    n_drifted = df["drifted"].sum()
    if n_drifted:
        logger.warning(f"Feature drift detected: {n_drifted}/{len(df)} features drifted")
    else:
        logger.info("No significant feature drift detected")
    return df


# ===================================================================
# KS Test for distribution shift
# ===================================================================

def ks_test(reference: np.ndarray, current: np.ndarray) -> Dict[str, float]:
    """
    Two-sample Kolmogorov-Smirnov test.

    Returns KS statistic and p-value.
    p < 0.05 → distributions are significantly different.
    """
    from scipy.stats import ks_2samp

    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]

    stat, pvalue = ks_2samp(ref, cur)
    return {"ks_statistic": float(stat), "p_value": float(pvalue)}


# ===================================================================
# Performance degradation tracking
# ===================================================================

def track_performance(
    historical_metrics: List[Dict[str, float]],
    current_metrics: Dict[str, float],
    primary_metric: str = "mae",
    degradation_threshold: float = 0.15,
) -> Dict[str, any]:
    """
    Compare current metrics against historical baseline.

    Flags degradation if current metric is > threshold % worse
    than the historical average.
    """
    if not historical_metrics:
        return {
            "baseline": None,
            "current": current_metrics.get(primary_metric),
            "degradation_pct": 0.0,
            "trigger_retrain": False,
        }

    baseline_values = [m[primary_metric] for m in historical_metrics if primary_metric in m]
    baseline = np.mean(baseline_values) if baseline_values else 0.0
    current = current_metrics.get(primary_metric, 0.0)

    if baseline > 0:
        degradation = (current - baseline) / baseline
    else:
        degradation = 0.0

    trigger = degradation > degradation_threshold

    result = {
        "baseline": round(baseline, 4),
        "current": round(current, 4),
        "degradation_pct": round(degradation * 100, 2),
        "trigger_retrain": trigger,
    }

    if trigger:
        logger.warning(
            f"Performance degradation: {primary_metric} degraded "
            f"{result['degradation_pct']:.1f}% — RETRAIN RECOMMENDED"
        )
    else:
        logger.info(
            f"Performance stable: {primary_metric} "
            f"baseline={baseline:.4f}, current={current:.4f}"
        )

    return result


# ===================================================================
# Retraining decision
# ===================================================================

def should_retrain(
    drift_report: pd.DataFrame,
    perf_report: Dict,
    days_since_train: int,
    max_days: int = 30,
    max_drifted_features_pct: float = 0.20,
) -> Dict[str, any]:
    """
    Decide whether to retrain based on drift, performance, and staleness.

    Triggers (any one is sufficient):
    1. Performance degradation exceeds threshold
    2. >20% of features show significant drift
    3. Model is older than max_days
    """
    drift_pct = drift_report["drifted"].mean() if len(drift_report) > 0 else 0.0

    reasons = []
    if perf_report.get("trigger_retrain", False):
        reasons.append(f"performance_degraded_{perf_report['degradation_pct']:.1f}%")
    if drift_pct > max_drifted_features_pct:
        reasons.append(f"feature_drift_{drift_pct*100:.0f}%_features")
    if days_since_train > max_days:
        reasons.append(f"model_stale_{days_since_train}_days")

    decision = {
        "retrain": len(reasons) > 0,
        "reasons": reasons,
        "drift_pct": round(drift_pct * 100, 1),
        "days_since_train": days_since_train,
    }

    if decision["retrain"]:
        logger.warning(f"RETRAIN TRIGGERED: {', '.join(reasons)}")
    else:
        logger.info("No retraining needed")

    return decision
