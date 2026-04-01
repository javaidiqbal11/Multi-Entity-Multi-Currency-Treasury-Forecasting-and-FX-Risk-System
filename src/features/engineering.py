"""
Feature engineering for treasury cash-flow forecasting.

Feature groups:
1. Lag features         – capture autoregressive structure
2. Rolling statistics   – smoothed trend & volatility signals
3. Calendar features    – day-of-week, month, quarter, month-end flags
4. Fourier features     – long-range seasonality without dummy explosion
5. FX-derived features  – returns, rolling vol, momentum
6. Regime indicators    – volatility-regime flags for tail-risk awareness
7. Horizon feature      – for direct multi-step forecasting with ML models

All features use strictly past data to prevent look-ahead bias.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from loguru import logger


# ===================================================================
# 1. Lag features
# ===================================================================

def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: List[int],
    group_cols: List[str],
) -> pd.DataFrame:
    """
    Add lagged values of the target within each group.

    Why lags matter: Cash flows exhibit strong autocorrelation — yesterday's
    value is the single best predictor of today's.  Multiple horizons (1, 7, 30)
    capture daily persistence AND weekly/monthly cycles.
    """
    df = df.copy()
    for lag in lags:
        col_name = f"{target_col}_lag_{lag}"
        df[col_name] = df.groupby(group_cols)[target_col].shift(lag)
    return df


# ===================================================================
# 2. Rolling statistics
# ===================================================================

def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: List[int],
    group_cols: List[str],
) -> pd.DataFrame:
    """
    Add rolling mean, std, min, max for each window size.

    Why rolling stats: They smooth noise and expose the underlying trend
    (rolling mean) and current volatility regime (rolling std).  A spike
    in rolling std signals regime change — critical for hedge sizing.
    """
    df = df.copy()
    for w in windows:
        grp = df.groupby(group_cols)[target_col]
        df[f"{target_col}_rmean_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
        )
        df[f"{target_col}_rstd_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=max(1, w // 2)).std()
        )
        df[f"{target_col}_rmin_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=max(1, w // 2)).min()
        )
        df[f"{target_col}_rmax_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=max(1, w // 2)).max()
        )
    return df


# ===================================================================
# 3. Calendar / seasonal features
# ===================================================================

def add_calendar_features(
    df: pd.DataFrame,
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Add deterministic calendar features.

    Why calendar: Treasury cash flows are strongly driven by business
    rhythms — payroll on 1st/15th, tax on quarter-end, invoice cycles
    on month-end.  These features let the model learn those patterns.
    """
    df = df.copy()
    dt = pd.to_datetime(df[date_col])

    df["day_of_week"] = dt.dt.dayofweek          # 0=Mon … 4=Fri
    df["day_of_month"] = dt.dt.day
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    df["is_quarter_end"] = dt.dt.is_quarter_end.astype(int)
    df["is_year_end"] = dt.dt.is_year_end.astype(int)

    return df


# ===================================================================
# 4. Fourier features
# ===================================================================

def add_fourier_features(
    df: pd.DataFrame,
    date_col: str = "date",
    periods: List[int] = None,
    order: int = 3,
) -> pd.DataFrame:
    """
    Add Fourier sin/cos terms for multiple seasonal periods.

    Why Fourier: Dummy encoding 252 business days would explode
    dimensionality.  Fourier terms capture smooth seasonal curves
    with only 2×order features per period — far more efficient.
    Periods: 5 (weekly), 21 (monthly), 63 (quarterly), 252 (yearly).
    """
    if periods is None:
        periods = [5, 21, 63, 252]

    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    day_of_year = dt.dt.dayofyear.values.astype(float)

    for period in periods:
        for k in range(1, order + 1):
            df[f"fourier_sin_{period}_{k}"] = np.sin(2 * np.pi * k * day_of_year / period)
            df[f"fourier_cos_{period}_{k}"] = np.cos(2 * np.pi * k * day_of_year / period)

    return df


# ===================================================================
# 5. FX-derived features
# ===================================================================

def add_fx_features(
    df: pd.DataFrame,
    fx_cols: List[str],
    group_cols: List[str],
) -> pd.DataFrame:
    """
    Add FX returns, rolling volatility, and momentum.

    Why FX features: Cash flows denominated in foreign currencies are
    directly impacted by exchange-rate moves.  FX momentum signals
    help the model anticipate directional exposure changes.
    """
    df = df.copy()
    for col in fx_cols:
        # Daily log-return (within each group — dates are aligned)
        df[f"{col}_return"] = df.groupby(group_cols)[col].transform(
            lambda s: np.log(s / s.shift(1))
        )
        # 5-day rolling volatility
        df[f"{col}_vol_5"] = df.groupby(group_cols)[f"{col}_return"].transform(
            lambda s: s.rolling(5, min_periods=2).std()
        )
        # 20-day momentum
        df[f"{col}_mom_20"] = df.groupby(group_cols)[col].transform(
            lambda s: s / s.shift(20) - 1
        )
    return df


# ===================================================================
# 6. Regime indicators
# ===================================================================

def add_regime_indicators(
    df: pd.DataFrame,
    target_col: str,
    group_cols: List[str],
    window: int = 30,
) -> pd.DataFrame:
    """
    Add volatility-regime flag: 0 = low-vol, 1 = normal, 2 = high-vol.

    Why regime: Financial time series exhibit regime switching.
    High-vol regimes widen prediction intervals and should trigger
    more conservative hedge sizing.  The model can learn regime-
    dependent behaviour through this signal.
    """
    df = df.copy()
    rolling_std = df.groupby(group_cols)[target_col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=window // 2).std()
    )
    overall_std = df.groupby(group_cols)[target_col].transform("std")

    df["volatility_regime"] = 1  # normal
    df.loc[rolling_std < 0.5 * overall_std, "volatility_regime"] = 0   # low
    df.loc[rolling_std > 1.5 * overall_std, "volatility_regime"] = 2   # high

    return df


# ===================================================================
# 7. Encode categorical columns
# ===================================================================

def encode_categoricals(
    df: pd.DataFrame,
    cat_cols: List[str] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns; return mapping for inverse."""
    if cat_cols is None:
        cat_cols = ["entity_id", "currency"]

    df = df.copy()
    mappings = {}
    for col in cat_cols:
        if col in df.columns:
            codes, uniques = pd.factorize(df[col])
            df[f"{col}_encoded"] = codes
            mappings[col] = dict(enumerate(uniques))

    return df, mappings


# ===================================================================
# Master feature-engineering pipeline
# ===================================================================

def engineer_features(
    df: pd.DataFrame,
    config: dict,
    target_col: str = "net_cashflow",
) -> pd.DataFrame:
    """
    Apply all feature-engineering steps and return the enriched DataFrame.
    Drops rows with NaN features (from lag/rolling warm-up).
    """
    logger.info("=== Feature engineering start ===")

    group_cols = ["entity_id", "currency"]
    feat_cfg = config.get("features", {})

    # Lags
    lags = feat_cfg.get("lag_periods", [1, 2, 3, 5, 7, 14, 21, 30])
    df = add_lag_features(df, target_col, lags, group_cols)

    # Rolling
    windows = feat_cfg.get("rolling_windows", [7, 14, 30, 60])
    df = add_rolling_features(df, target_col, windows, group_cols)

    # Calendar
    df = add_calendar_features(df)

    # Fourier
    periods = feat_cfg.get("fourier_periods", [5, 21, 63, 252])
    order = feat_cfg.get("fourier_order", 3)
    df = add_fourier_features(df, periods=periods, order=order)

    # FX features
    fx_cols = [c for c in df.columns if c in ["EURUSD", "GBPUSD", "USDJPY", "USDINR"]]
    if fx_cols:
        df = add_fx_features(df, fx_cols, group_cols)

    # Regime
    df = add_regime_indicators(df, target_col, group_cols)

    # Encode categoricals
    df, cat_maps = encode_categoricals(df)

    # Drop warm-up NaN rows
    n_before = len(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(
        f"Feature engineering complete: {len(df)} rows "
        f"({n_before - len(df)} warm-up rows dropped)"
    )

    return df


# ===================================================================
# Prepare ML training data (direct multi-horizon)
# ===================================================================

def prepare_ml_data(
    df: pd.DataFrame,
    target_col: str = "net_cashflow",
    horizon_list: Optional[List[int]] = None,
    feature_exclude: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Build tabular training data for direct multi-horizon forecasting.

    For each row (date, entity, currency) and each horizon h, we create
    a sample with features computed at that date + horizon column, and
    the target = net_cashflow h days ahead.

    Returns (X, y, feature_names).
    """
    if horizon_list is None:
        horizon_list = list(range(1, 31))

    if feature_exclude is None:
        feature_exclude = [
            "date", "entity_id", "currency", "pair",
            "base_currency", "quote_currency",
            "inflow", "outflow", target_col,
            "inflow_missing", "outflow_missing", "net_cashflow_missing",
        ]

    group_cols = ["entity_id", "currency"]
    feature_cols = [c for c in df.columns if c not in feature_exclude]

    samples = []
    targets = []

    for _, grp in df.groupby(group_cols):
        grp = grp.sort_values("date").reset_index(drop=True)
        values = grp[target_col].values

        for h in horizon_list:
            # Features: all rows except the last h (no target available)
            valid = grp.iloc[: len(grp) - h].copy()
            valid["horizon"] = h

            # Target: the value h steps ahead
            target_vals = values[h: h + len(valid)]

            # Calendar features of the TARGET date
            target_dates = grp["date"].iloc[h: h + len(valid)].values
            target_dt = pd.to_datetime(target_dates)
            valid["target_dayofweek"] = target_dt.dayofweek
            valid["target_month"] = target_dt.month

            samples.append(valid)
            targets.append(pd.Series(target_vals, index=valid.index))

    X = pd.concat(samples, ignore_index=True)
    y = pd.concat(targets, ignore_index=True)

    final_features = [c for c in X.columns if c not in feature_exclude]

    logger.info(
        f"ML data prepared: X={X[final_features].shape}, y={len(y)}, "
        f"horizons={min(horizon_list)}-{max(horizon_list)}"
    )

    return X[final_features], y, final_features
