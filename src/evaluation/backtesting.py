"""
Walk-forward backtesting framework.

Why walk-forward (not k-fold):
- Time-series data has temporal ordering; random splits leak future info
- Walk-forward simulates how the model will be used in production
- Each fold uses only past data for training, future data for testing

Supports:
- Expanding window (all history up to split)
- Rolling window (fixed lookback)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from loguru import logger

from src.evaluation.metrics import compute_all_metrics


# ===================================================================
# Split generator
# ===================================================================

def walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    test_size: int = 30,
    gap: int = 0,
    min_train_size: int = 365,
    strategy: str = "expanding",
    rolling_window: Optional[int] = None,
) -> List[Dict[str, slice]]:
    """
    Generate train/test index splits for walk-forward validation.

    Parameters
    ----------
    n_samples : int
        Total number of time-ordered samples.
    n_splits : int
        Number of backtest folds.
    test_size : int
        Number of samples in each test fold.
    gap : int
        Gap between train end and test start (prevents leakage from
        rolling features that look back).
    min_train_size : int
        Minimum training samples in the first fold.
    strategy : str
        "expanding" — train grows with each fold.
        "rolling"  — train has fixed window size.
    rolling_window : int or None
        Fixed window size when strategy="rolling".

    Returns
    -------
    List of dicts with 'train' and 'test' slices.
    """
    splits = []
    total_test = n_splits * test_size
    first_test_start = n_samples - total_test

    if first_test_start < min_train_size:
        first_test_start = min_train_size
        n_splits = (n_samples - first_test_start) // test_size
        logger.warning(f"Reduced to {n_splits} splits to ensure min_train_size={min_train_size}")

    for i in range(n_splits):
        test_start = first_test_start + i * test_size
        test_end = test_start + test_size

        if strategy == "rolling" and rolling_window:
            train_start = max(0, test_start - gap - rolling_window)
        else:
            train_start = 0

        train_end = test_start - gap

        if train_end <= train_start or test_end > n_samples:
            continue

        splits.append({
            "train": slice(train_start, train_end),
            "test": slice(test_start, min(test_end, n_samples)),
            "fold": i,
        })

    logger.info(
        f"Walk-forward: {len(splits)} folds, "
        f"strategy={strategy}, test_size={test_size}"
    )
    return splits


# ===================================================================
# Backtester for ML models
# ===================================================================

def backtest_ml_model(
    model_class,
    model_params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    splits: List[Dict],
    feature_cols: List[str],
) -> Dict[str, float]:
    """
    Run walk-forward backtest for an ML model.

    Returns averaged metrics across all folds.
    """
    fold_metrics = []

    for split in splits:
        X_train = X.iloc[split["train"]][feature_cols]
        y_train = y.iloc[split["train"]]
        X_test = X.iloc[split["test"]][feature_cols]
        y_test = y.iloc[split["test"]].values

        # Fit
        model = model_class(**model_params)
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        lower_95, upper_95 = model.predict_intervals(X_test, confidence=0.95)
        lower_80, upper_80 = model.predict_intervals(X_test, confidence=0.80)

        # Metrics
        metrics = compute_all_metrics(
            y_test, y_pred, lower_95, upper_95, lower_80, upper_80
        )
        metrics["fold"] = split["fold"]
        fold_metrics.append(metrics)

        logger.debug(
            f"Fold {split['fold']}: MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}"
        )

    # Average across folds
    result_df = pd.DataFrame(fold_metrics)
    avg = result_df.drop(columns=["fold"]).mean().to_dict()
    avg["n_folds"] = len(fold_metrics)

    logger.info(
        f"Backtest complete: avg MAE={avg['mae']:.2f}, "
        f"avg RMSE={avg['rmse']:.2f}, folds={len(fold_metrics)}"
    )
    return avg


# ===================================================================
# Backtester for statistical models (per series)
# ===================================================================

def backtest_statistical_model(
    model_class,
    model_params: dict,
    series: pd.Series,
    n_splits: int = 5,
    test_size: int = 30,
    min_train_size: int = 365,
) -> Dict[str, float]:
    """
    Run walk-forward backtest for a statistical (local) model.

    The model is re-fit on each fold using only the training portion
    of the single time series.
    """
    n = len(series)
    splits = walk_forward_splits(
        n, n_splits=n_splits, test_size=test_size,
        min_train_size=min_train_size
    )

    fold_metrics = []

    for split in splits:
        train = series.iloc[split["train"]]
        test = series.iloc[split["test"]].values

        model = model_class(**model_params)
        model.fit(pd.DataFrame(), train)

        h = len(test)
        y_pred = model.predict(horizon=h)
        lower_95, upper_95 = model.predict_intervals(confidence=0.95, horizon=h)
        lower_80, upper_80 = model.predict_intervals(confidence=0.80, horizon=h)

        # Align lengths
        min_len = min(len(test), len(y_pred))
        metrics = compute_all_metrics(
            test[:min_len], y_pred[:min_len],
            lower_95[:min_len], upper_95[:min_len],
            lower_80[:min_len], upper_80[:min_len],
        )
        metrics["fold"] = split["fold"]
        fold_metrics.append(metrics)

    result_df = pd.DataFrame(fold_metrics)
    avg = result_df.drop(columns=["fold"]).mean().to_dict()
    avg["n_folds"] = len(fold_metrics)
    return avg
