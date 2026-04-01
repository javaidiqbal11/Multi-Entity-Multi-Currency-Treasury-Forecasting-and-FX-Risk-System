"""
Statistical forecasting models: ARIMA/SARIMA and Exponential Smoothing (ETS).

These are *local* models — one model per entity-currency time series.
They excel at capturing linear trends and fixed seasonality but struggle
with complex non-linear interactions and external regressors.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Tuple

from src.models.base import BaseForecaster
from loguru import logger

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ===================================================================
# ARIMA / SARIMA
# ===================================================================

class ARIMAForecaster(BaseForecaster):
    """
    ARIMA with optional seasonal component (SARIMA).

    When to use:
    - Baseline model for comparison
    - Series with clear trend and/or fixed periodicity
    - Small data that can't support gradient boosting

    Limitations:
    - Assumes linearity
    - Single-series (no cross-entity learning)
    - Slow fitting for long series
    """

    name = "arima"
    model_type = "statistical"

    def __init__(self, order=(2, 1, 2), seasonal_order=(1, 1, 1, 5), **kwargs):
        super().__init__(order=order, seasonal_order=seasonal_order, **kwargs)
        self.order = order
        self.seasonal_order = seasonal_order
        self._train_series = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> "ARIMAForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self._train_series = y_train.values.astype(float)

        try:
            self.model = SARIMAX(
                self._train_series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
            self.is_fitted = True
            logger.debug(f"ARIMA fit: AIC={self.model.aic:.1f}")
        except Exception as e:
            logger.warning(f"ARIMA fit failed: {e} — falling back to simple order")
            self.model = SARIMAX(
                self._train_series,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=100)
            self.is_fitted = True

        return self

    def predict(self, X_test: pd.DataFrame = None, horizon: int = 30, **kwargs) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        h = len(X_test) if X_test is not None else horizon
        forecast = self.model.forecast(steps=h)
        return forecast.values if hasattr(forecast, "values") else np.array(forecast)

    def predict_intervals(
        self, X_test: pd.DataFrame = None, confidence: float = 0.95, horizon: int = 30, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = len(X_test) if X_test is not None else horizon
        alpha = 1 - confidence
        pred = self.model.get_forecast(steps=h)
        ci = pred.conf_int(alpha=alpha)
        lower = ci.iloc[:, 0].values
        upper = ci.iloc[:, 1].values
        return lower, upper


# ===================================================================
# Exponential Smoothing (ETS)
# ===================================================================

class ETSForecaster(BaseForecaster):
    """
    Holt-Winters Exponential Smoothing.

    When to use:
    - Series with trend + seasonality but no external regressors
    - Very fast to fit — good for many series in batch

    Limitations:
    - Cannot incorporate exogenous variables
    - Assumes additive or multiplicative decomposition
    """

    name = "ets"
    model_type = "statistical"

    def __init__(self, seasonal_periods=5, trend="add", seasonal="add", **kwargs):
        super().__init__(
            seasonal_periods=seasonal_periods,
            trend=trend,
            seasonal=seasonal,
            **kwargs,
        )
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> "ETSForecaster":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        series = y_train.values.astype(float)

        try:
            self.model = ExponentialSmoothing(
                series,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
            ).fit(optimized=True)
            self.is_fitted = True
        except Exception as e:
            logger.warning(f"ETS with seasonal failed: {e} — fitting without seasonal")
            self.model = ExponentialSmoothing(
                series, trend=self.trend, seasonal=None
            ).fit(optimized=True)
            self.is_fitted = True

        return self

    def predict(self, X_test: pd.DataFrame = None, horizon: int = 30, **kwargs) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        h = len(X_test) if X_test is not None else horizon
        return self.model.forecast(h)

    def predict_intervals(
        self, X_test: pd.DataFrame = None, confidence: float = 0.95, horizon: int = 30, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """ETS doesn't natively support intervals — use residual-based approximation."""
        h = len(X_test) if X_test is not None else horizon
        point = self.predict(X_test, horizon=h)
        residuals = self.model.resid
        std = np.std(residuals)

        from scipy.stats import norm
        z = norm.ppf(0.5 + confidence / 2)
        steps = np.arange(1, h + 1)
        width = z * std * np.sqrt(steps)  # widen with horizon

        return point - width, point + width
