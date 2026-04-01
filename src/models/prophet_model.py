"""
Prophet forecasting wrapper.

Prophet is a local model (one per series) designed for business time series
with strong seasonality and holiday effects.

Made optional — if Prophet is not installed, this module gracefully degrades.
"""

import numpy as np
import pandas as pd
from typing import Tuple

from src.models.base import BaseForecaster
from loguru import logger


class ProphetForecaster(BaseForecaster):
    """
    Facebook Prophet wrapper.

    When to use:
    - Series with multiple strong seasonalities (weekly, monthly, yearly)
    - When you need interpretable decomposition (trend + seasonality)
    - Quick baseline with minimal tuning

    Limitations:
    - Local model (no cross-entity learning)
    - Cannot use arbitrary tabular features
    - Fitting is slow for many series
    """

    name = "prophet"
    model_type = "prophet"

    def __init__(
        self,
        yearly_seasonality=True,
        weekly_seasonality=True,
        changepoint_prior_scale=0.05,
        **kwargs,
    ):
        super().__init__(
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            changepoint_prior_scale=changepoint_prior_scale,
            **kwargs,
        )
        self._prophet_available = True
        try:
            from prophet import Prophet  # noqa: F401
        except ImportError:
            self._prophet_available = False
            logger.warning("Prophet not installed — ProphetForecaster will be skipped")

    def fit(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs
    ) -> "ProphetForecaster":
        if not self._prophet_available:
            self.is_fitted = False
            return self

        from prophet import Prophet

        # Prophet expects columns: ds, y
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(X_train["date"]) if "date" in X_train.columns
                  else X_train.index,
            "y": y_train.values,
        })

        self.model = Prophet(
            yearly_seasonality=self.params["yearly_seasonality"],
            weekly_seasonality=self.params["weekly_seasonality"],
            changepoint_prior_scale=self.params["changepoint_prior_scale"],
        )

        # Suppress Prophet's verbose logging
        import logging
        logging.getLogger("prophet").setLevel(logging.WARNING)
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

        self.model.fit(prophet_df)
        self.is_fitted = True
        logger.info("Prophet fitted")
        return self

    def predict(
        self, X_test: pd.DataFrame = None, horizon: int = 30, **kwargs
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Prophet not fitted or not available")

        if X_test is not None and "date" in X_test.columns:
            future = pd.DataFrame({"ds": pd.to_datetime(X_test["date"])})
        else:
            future = self.model.make_future_dataframe(periods=horizon, freq="B")
            future = future.tail(horizon)

        forecast = self.model.predict(future)
        return forecast["yhat"].values[-horizon:]

    def predict_intervals(
        self,
        X_test: pd.DataFrame = None,
        confidence: float = 0.95,
        horizon: int = 30,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Prophet not fitted or not available")

        # Prophet uses interval_width during fitting; approximate here
        if X_test is not None and "date" in X_test.columns:
            future = pd.DataFrame({"ds": pd.to_datetime(X_test["date"])})
        else:
            future = self.model.make_future_dataframe(periods=horizon, freq="B")
            future = future.tail(horizon)

        forecast = self.model.predict(future)

        # Scale default 80% interval to requested confidence
        yhat = forecast["yhat"].values[-horizon:]
        lower_80 = forecast["yhat_lower"].values[-horizon:]
        upper_80 = forecast["yhat_upper"].values[-horizon:]

        # Prophet default interval is 80%. Scale for other confidences.
        from scipy.stats import norm
        z_80 = norm.ppf(0.90)
        z_target = norm.ppf(0.5 + confidence / 2)
        scale = z_target / z_80

        half_width_80 = (upper_80 - lower_80) / 2
        lower = yhat - half_width_80 * scale
        upper = yhat + half_width_80 * scale

        return lower, upper
