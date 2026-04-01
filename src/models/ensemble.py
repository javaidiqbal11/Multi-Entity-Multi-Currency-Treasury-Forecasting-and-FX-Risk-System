"""
Model selection and simple ensembling.

Provides:
- ModelSelector: runs backtest across all candidates and picks the best
- Simple average ensemble of top-N models
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from src.models.base import BaseForecaster
from src.models.statistical import ARIMAForecaster, ETSForecaster
from src.models.ml_models import XGBoostForecaster, LightGBMForecaster
from src.models.prophet_model import ProphetForecaster
from loguru import logger


# ===================================================================
# Model registry
# ===================================================================

MODEL_REGISTRY: Dict[str, type] = {
    "arima": ARIMAForecaster,
    "ets": ETSForecaster,
    "xgboost": XGBoostForecaster,
    "lightgbm": LightGBMForecaster,
    "prophet": ProphetForecaster,
}


def create_model(name: str, config: dict) -> BaseForecaster:
    """Instantiate a model by name using config hyperparameters."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY)}")

    model_params = config.get("models", {}).get(name, {})
    return MODEL_REGISTRY[name](**model_params)


def create_all_candidates(config: dict) -> Dict[str, BaseForecaster]:
    """Create all candidate models from config."""
    candidates = config.get("models", {}).get("candidates", ["lightgbm"])
    models = {}
    for name in candidates:
        try:
            models[name] = create_model(name, config)
        except Exception as e:
            logger.warning(f"Skipping model {name}: {e}")
    return models


# ===================================================================
# Model selector
# ===================================================================

class ModelSelector:
    """
    Compare models on backtest metrics and select the best one.

    Strategy:
    1. Run backtest for each candidate
    2. Rank by primary metric (default: MAE)
    3. Optionally ensemble top-N models
    """

    def __init__(
        self,
        candidates: Dict[str, BaseForecaster],
        primary_metric: str = "mae",
    ):
        self.candidates = candidates
        self.primary_metric = primary_metric
        self.results: Dict[str, dict] = {}
        self.best_model_name: Optional[str] = None
        self.best_model: Optional[BaseForecaster] = None

    def evaluate(self, backtest_results: Dict[str, dict]) -> str:
        """
        Given backtest_results keyed by model name with metric dicts,
        select the best model.

        Parameters
        ----------
        backtest_results : dict
            {model_name: {"mae": float, "rmse": float, "mape": float, ...}}

        Returns
        -------
        str : name of the best model
        """
        self.results = backtest_results

        scoreboard = {
            name: metrics.get(self.primary_metric, float("inf"))
            for name, metrics in backtest_results.items()
        }

        self.best_model_name = min(scoreboard, key=scoreboard.get)
        self.best_model = self.candidates[self.best_model_name]

        logger.info(f"Model selection — best: {self.best_model_name}")
        for name, score in sorted(scoreboard.items(), key=lambda x: x[1]):
            logger.info(f"  {name}: {self.primary_metric}={score:.4f}")

        return self.best_model_name

    def get_scoreboard(self) -> pd.DataFrame:
        """Return comparison table."""
        return pd.DataFrame(self.results).T.sort_values(self.primary_metric)
