"""Tests for feature engineering."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.features.engineering import (
    add_lag_features, add_rolling_features,
    add_calendar_features, add_fourier_features,
    add_regime_indicators,
)


@pytest.fixture
def sample_series():
    dates = pd.bdate_range("2023-01-01", "2023-12-31")
    np.random.seed(42)
    return pd.DataFrame({
        "date": dates,
        "entity_id": "e1",
        "currency": "USD",
        "net_cashflow": np.random.normal(100000, 15000, len(dates)),
    })


def test_lag_features(sample_series):
    df = add_lag_features(sample_series, "net_cashflow", [1, 7], ["entity_id", "currency"])
    assert "net_cashflow_lag_1" in df.columns
    assert "net_cashflow_lag_7" in df.columns
    assert df["net_cashflow_lag_1"].iloc[0] != df["net_cashflow_lag_1"].iloc[1] or pd.isna(df["net_cashflow_lag_1"].iloc[0])


def test_rolling_features(sample_series):
    df = add_rolling_features(sample_series, "net_cashflow", [7, 14], ["entity_id", "currency"])
    assert "net_cashflow_rmean_7" in df.columns
    assert "net_cashflow_rstd_14" in df.columns


def test_calendar_features(sample_series):
    df = add_calendar_features(sample_series)
    assert "day_of_week" in df.columns
    assert "month" in df.columns
    assert "is_month_end" in df.columns
    assert df["day_of_week"].between(0, 4).all()


def test_fourier_features(sample_series):
    df = add_fourier_features(sample_series, periods=[5, 21], order=2)
    assert "fourier_sin_5_1" in df.columns
    assert "fourier_cos_21_2" in df.columns
    assert df["fourier_sin_5_1"].between(-1, 1).all()


def test_regime_indicators(sample_series):
    df = add_regime_indicators(sample_series, "net_cashflow", ["entity_id", "currency"])
    assert "volatility_regime" in df.columns
    assert set(df["volatility_regime"].dropna().unique()).issubset({0, 1, 2})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
