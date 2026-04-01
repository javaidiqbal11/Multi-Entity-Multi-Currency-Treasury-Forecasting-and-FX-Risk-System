"""
Data preprocessing pipeline.

Handles:
- Business-day alignment
- Missing value imputation (forward-fill with decay flagging)
- Outlier detection & capping (IQR-based)
- Merging cash-flow and FX data into a unified dataset
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from loguru import logger


# ---------------------------------------------------------------------------
# Business-day alignment
# ---------------------------------------------------------------------------

def align_to_business_days(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Keep only business-day rows; do NOT interpolate weekends."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    mask = df[date_col].dt.weekday < 5  # Mon-Fri
    dropped = (~mask).sum()
    if dropped:
        logger.debug(f"Dropped {dropped} non-business-day rows")
    return df.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Missing-value handling
# ---------------------------------------------------------------------------

def handle_missing_values(
    df: pd.DataFrame,
    value_cols: list,
    group_cols: list,
    method: str = "ffill",
    max_gap: int = 5,
) -> pd.DataFrame:
    """
    Impute missing values within each group using forward-fill.
    Adds binary *_missing flag columns so the model can learn from missingness.
    """
    df = df.copy()

    for col in value_cols:
        flag_col = f"{col}_missing"
        df[flag_col] = df[col].isna().astype(int)

    def _fill_group(g: pd.DataFrame) -> pd.DataFrame:
        for col in value_cols:
            g[col] = g[col].ffill(limit=max_gap)
            g[col] = g[col].bfill(limit=2)  # back-fill small leading gaps
        return g

    df = df.groupby(group_cols, group_keys=False).apply(_fill_group)

    remaining = df[value_cols].isna().sum().sum()
    if remaining:
        logger.warning(f"{remaining} NaNs remain after imputation — filling with 0")
        df[value_cols] = df[value_cols].fillna(0)

    return df


# ---------------------------------------------------------------------------
# Outlier detection & capping
# ---------------------------------------------------------------------------

def detect_outliers_iqr(
    series: pd.Series,
    factor: float = 3.0,
) -> pd.Series:
    """Return boolean mask where True = outlier (beyond factor × IQR)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    return (series < lower) | (series > upper)


def cap_outliers(
    df: pd.DataFrame,
    columns: list,
    group_cols: list,
    factor: float = 3.0,
) -> pd.DataFrame:
    """Winsorize outliers within each group using IQR capping."""
    df = df.copy()

    def _cap(g: pd.DataFrame) -> pd.DataFrame:
        for col in columns:
            q1, q3 = g[col].quantile(0.25), g[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - factor * iqr, q3 + factor * iqr
            clipped = g[col].clip(lower, upper)
            n_clipped = (g[col] != clipped).sum()
            if n_clipped:
                logger.debug(f"Capped {n_clipped} outliers in {col}")
            g[col] = clipped
        return g

    return df.groupby(group_cols, group_keys=False).apply(_cap)


# ---------------------------------------------------------------------------
# Merge cash flows + FX
# ---------------------------------------------------------------------------

def merge_cashflows_fx(
    cashflows: pd.DataFrame,
    fx_rates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pivot FX rates wide and merge onto cash-flow data by date.

    Result has one row per (date, entity_id, currency) with additional
    columns for each FX pair rate.
    """
    cashflows = cashflows.copy()
    fx_rates = fx_rates.copy()

    # Pivot FX to wide: date | EURUSD | GBPUSD | …
    fx_wide = fx_rates.pivot_table(
        index="date", columns="pair", values="rate", aggfunc="first"
    ).reset_index()
    fx_wide.columns.name = None

    # Merge
    merged = cashflows.merge(fx_wide, on="date", how="left")

    # Forward-fill FX for any missing days (holidays where cash flows exist)
    fx_cols = [c for c in fx_wide.columns if c != "date"]
    merged[fx_cols] = merged[fx_cols].ffill().bfill()

    logger.info(
        f"Merged dataset: {len(merged)} rows, "
        f"FX cols: {fx_cols}"
    )
    return merged


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(
    cashflows: pd.DataFrame,
    fx_rates: pd.DataFrame,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline and return a clean merged DataFrame."""
    logger.info("=== Preprocessing pipeline start ===")

    # 1. Business-day alignment
    cashflows = align_to_business_days(cashflows)
    fx_rates = align_to_business_days(fx_rates)

    # 2. Handle missing cash-flow values
    value_cols = ["inflow", "outflow", "net_cashflow"]
    group_cols = ["entity_id", "currency"]
    cashflows = handle_missing_values(cashflows, value_cols, group_cols)

    # 3. Cap outliers
    cashflows = cap_outliers(cashflows, value_cols, group_cols, factor=3.0)

    # 4. Merge with FX
    merged = merge_cashflows_fx(cashflows, fx_rates)

    logger.info(f"=== Preprocessing complete: {merged.shape} ===")
    return merged
