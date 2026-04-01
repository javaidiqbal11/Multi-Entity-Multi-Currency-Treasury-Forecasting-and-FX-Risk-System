"""
Gradient-boosting forecasting models: XGBoost and LightGBM.

These are *global* models — trained on all entity-currency pairs simultaneously
with entity/currency encoded as features.  This enables cross-entity knowledge
transfer and works well even for entities with limited history.

Both support native quantile regression for prediction intervals.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple

from src.models.base import BaseForecaster
from loguru import logger


# ===================================================================
# XGBoost
# ===================================================================

class XGBoostForecaster(BaseForecaster):
    """
    XGBoost with quantile regression for prediction intervals.

    When to use:
    - Medium-to-large datasets with rich feature sets
    - Need for feature importance and interpretability
    - Robust to outliers and missing features

    Tradeoffs vs LightGBM:
    - Slightly slower training, comparable accuracy
    - Better for smaller datasets (less prone to overfitting)
    """

    name = "xgboost"
    model_type = "ml"

    def __init__(
        self,
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        **kwargs,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            **kwargs,
        )
        self._quantile_models = {}  # keyed by quantile

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> "XGBoostForecaster":
        import xgboost as xgb

        self.feature_names_ = list(X_train.columns)

        # Point-estimate model (squared error)
        self.model = xgb.XGBRegressor(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            learning_rate=self.params["learning_rate"],
            subsample=self.params["subsample"],
            colsample_bytree=self.params["colsample_bytree"],
            min_child_weight=self.params["min_child_weight"],
            reg_alpha=self.params["reg_alpha"],
            reg_lambda=self.params["reg_lambda"],
            objective="reg:squarederror",
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)

        # Quantile models for prediction intervals
        for q in [0.025, 0.10, 0.90, 0.975]:
            qm = xgb.XGBRegressor(
                n_estimators=max(200, self.params["n_estimators"] // 2),
                max_depth=self.params["max_depth"],
                learning_rate=self.params["learning_rate"] * 1.5,
                subsample=self.params["subsample"],
                objective="reg:quantileerror",
                quantile_alpha=q,
                random_state=42,
                verbosity=0,
                n_jobs=-1,
            )
            qm.fit(X_train, y_train)
            self._quantile_models[q] = qm
            logger.debug(f"XGBoost quantile q={q} fitted")

        self.is_fitted = True
        logger.info("XGBoost fitted (point + 4 quantile models)")
        return self

    def predict(self, X_test: pd.DataFrame, **kwargs) -> np.ndarray:
        return self.model.predict(X_test[self.feature_names_])

    def predict_intervals(
        self, X_test: pd.DataFrame, confidence: float = 0.95, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        if confidence >= 0.95:
            lo_q, hi_q = 0.025, 0.975
        else:
            lo_q, hi_q = 0.10, 0.90

        lower = self._quantile_models[lo_q].predict(X_test[self.feature_names_])
        upper = self._quantile_models[hi_q].predict(X_test[self.feature_names_])
        return lower, upper

    def feature_importance(self) -> pd.Series:
        imp = self.model.feature_importances_
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


# ===================================================================
# LightGBM
# ===================================================================

class LightGBMForecaster(BaseForecaster):
    """
    LightGBM with quantile regression for prediction intervals.

    When to use:
    - Large datasets — faster training than XGBoost
    - High-cardinality categoricals (native support)
    - Production environments where speed matters

    Tradeoffs vs XGBoost:
    - Faster, handles categoricals natively
    - Can overfit on very small datasets
    """

    name = "lightgbm"
    model_type = "ml"

    def __init__(
        self,
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        **kwargs,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_samples=min_child_samples,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            **kwargs,
        )
        self._quantile_models = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> "LightGBMForecaster":
        import lightgbm as lgb

        self.feature_names_ = list(X_train.columns)

        # Point model
        self.model = lgb.LGBMRegressor(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            learning_rate=self.params["learning_rate"],
            num_leaves=self.params["num_leaves"],
            subsample=self.params["subsample"],
            colsample_bytree=self.params["colsample_bytree"],
            min_child_samples=self.params["min_child_samples"],
            reg_alpha=self.params["reg_alpha"],
            reg_lambda=self.params["reg_lambda"],
            objective="regression",
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)

        # Quantile models
        for q in [0.025, 0.10, 0.90, 0.975]:
            qm = lgb.LGBMRegressor(
                n_estimators=max(200, self.params["n_estimators"] // 2),
                max_depth=self.params["max_depth"],
                learning_rate=self.params["learning_rate"] * 1.5,
                num_leaves=self.params["num_leaves"],
                objective="quantile",
                alpha=q,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            qm.fit(X_train, y_train)
            self._quantile_models[q] = qm

        self.is_fitted = True
        logger.info("LightGBM fitted (point + 4 quantile models)")
        return self

    def predict(self, X_test: pd.DataFrame, **kwargs) -> np.ndarray:
        return self.model.predict(X_test[self.feature_names_])

    def predict_intervals(
        self, X_test: pd.DataFrame, confidence: float = 0.95, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        if confidence >= 0.95:
            lo_q, hi_q = 0.025, 0.975
        else:
            lo_q, hi_q = 0.10, 0.90

        lower = self._quantile_models[lo_q].predict(X_test[self.feature_names_])
        upper = self._quantile_models[hi_q].predict(X_test[self.feature_names_])
        return lower, upper

    def feature_importance(self) -> pd.Series:
        imp = self.model.feature_importances_
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)
