"""Tests for models and evaluation metrics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.evaluation.metrics import mae, rmse, mape, coverage, compute_all_metrics
from src.evaluation.backtesting import walk_forward_splits


class TestMetrics:
    def test_mae(self):
        y = np.array([100, 200, 300])
        p = np.array([110, 190, 310])
        assert mae(y, p) == 10.0

    def test_rmse(self):
        y = np.array([100, 200, 300])
        p = np.array([100, 200, 300])
        assert rmse(y, p) == 0.0

    def test_mape(self):
        y = np.array([100, 200])
        p = np.array([110, 220])
        result = mape(y, p)
        assert result == pytest.approx(10.0)

    def test_coverage(self):
        y = np.array([1, 2, 3, 4, 5])
        lo = np.array([0, 1, 2, 3, 4])
        hi = np.array([2, 3, 4, 5, 6])
        assert coverage(y, lo, hi) == 100.0

    def test_coverage_partial(self):
        y = np.array([1, 10])
        lo = np.array([0, 0])
        hi = np.array([2, 5])
        assert coverage(y, lo, hi) == 50.0

    def test_compute_all(self):
        y = np.array([100, 200, 300, 400, 500])
        p = np.array([110, 210, 290, 410, 490])
        m = compute_all_metrics(y, p)
        assert "mae" in m
        assert "rmse" in m
        assert "mape" in m


class TestBacktesting:
    def test_walk_forward_splits(self):
        splits = walk_forward_splits(
            n_samples=500, n_splits=3,
            test_size=30, min_train_size=100
        )
        assert len(splits) == 3
        for s in splits:
            assert s["train"].start < s["test"].start

    def test_no_overlap(self):
        splits = walk_forward_splits(
            n_samples=1000, n_splits=5,
            test_size=50, min_train_size=200
        )
        for s in splits:
            assert s["train"].stop <= s["test"].start

    def test_min_train_size(self):
        splits = walk_forward_splits(
            n_samples=300, n_splits=10,
            test_size=30, min_train_size=200
        )
        for s in splits:
            train_size = s["train"].stop - s["train"].start
            assert train_size >= 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
