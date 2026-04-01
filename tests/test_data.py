"""
Tests for the data layer — synthetic generation, ingestion, preprocessing.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.data.synthetic import generate_entity_cashflows, generate_fx_rates
from src.data.preprocessing import (
    align_to_business_days, handle_missing_values,
    cap_outliers, preprocess,
)


class TestSyntheticData:
    def test_cashflow_shape(self):
        df = generate_entity_cashflows(
            "test_entity", ["USD", "EUR"],
            "2023-01-01", "2023-12-31", seed=42
        )
        assert len(df) > 0
        assert set(df.columns) >= {"date", "entity_id", "currency", "inflow", "outflow", "net_cashflow"}

    def test_cashflow_currencies(self):
        df = generate_entity_cashflows(
            "test", ["USD", "EUR", "GBP"],
            "2023-06-01", "2023-12-31", seed=1
        )
        assert set(df["currency"].unique()) == {"USD", "EUR", "GBP"}

    def test_fx_rates_positive(self):
        pairs = {"EURUSD": {"mu": 1.08, "sigma": 0.006, "theta": 0.03}}
        df = generate_fx_rates(pairs, "2023-01-01", "2023-12-31", seed=42)
        assert (df["rate"] > 0).all()

    def test_fx_rates_pairs(self):
        pairs = {
            "EURUSD": {"mu": 1.08, "sigma": 0.006, "theta": 0.03},
            "GBPUSD": {"mu": 1.27, "sigma": 0.007, "theta": 0.03},
        }
        df = generate_fx_rates(pairs, "2023-01-01", "2023-06-30", seed=42)
        assert set(df["pair"].unique()) == {"EURUSD", "GBPUSD"}


class TestPreprocessing:
    @pytest.fixture
    def sample_df(self):
        dates = pd.bdate_range("2023-01-01", "2023-03-31")
        return pd.DataFrame({
            "date": dates,
            "entity_id": "e1",
            "currency": "USD",
            "inflow": np.random.uniform(100, 200, len(dates)),
            "outflow": np.random.uniform(80, 150, len(dates)),
            "net_cashflow": np.random.uniform(10, 50, len(dates)),
        })

    def test_business_day_alignment(self, sample_df):
        # Add weekend row
        weekend = pd.DataFrame([{
            "date": pd.Timestamp("2023-01-07"),  # Saturday
            "entity_id": "e1", "currency": "USD",
            "inflow": 100, "outflow": 80, "net_cashflow": 20,
        }])
        df = pd.concat([sample_df, weekend])
        result = align_to_business_days(df)
        assert result["date"].dt.weekday.max() < 5

    def test_missing_value_handling(self, sample_df):
        df = sample_df.copy()
        df.loc[5:7, "inflow"] = np.nan
        result = handle_missing_values(
            df, ["inflow", "outflow", "net_cashflow"],
            ["entity_id", "currency"]
        )
        assert result["inflow"].isna().sum() == 0
        assert "inflow_missing" in result.columns

    def test_outlier_capping(self, sample_df):
        df = sample_df.copy()
        df.loc[0, "net_cashflow"] = 1e9  # extreme outlier
        result = cap_outliers(df, ["net_cashflow"], ["entity_id", "currency"])
        assert result["net_cashflow"].max() < 1e9


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
