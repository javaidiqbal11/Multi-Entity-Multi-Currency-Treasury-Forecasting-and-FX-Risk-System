"""
Abstract base class for all forecasting models.

Every model must implement fit(), predict(), and predict_intervals().
Provides serialization via joblib and a uniform interface so the
backtesting engine and pipeline can swap models without code changes.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from loguru import logger


class BaseForecaster(ABC):
    """
    Uniform interface for all forecasters.

    Attributes
    ----------
    name : str          – Human-readable model name.
    model_type : str    – "ml" | "statistical" | "prophet"
    model : Any         – Underlying fitted model object.
    is_fitted : bool    – True after fit() completes.
    """

    name: str = "base"
    model_type: str = "base"

    def __init__(self, **params):
        self.params = params
        self.model: Any = None
        self.is_fitted: bool = False
        self.feature_names_: List[str] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **kwargs,
    ) -> "BaseForecaster":
        """Fit model on training data. Return self for chaining."""
        ...

    @abstractmethod
    def predict(
        self,
        X_test: pd.DataFrame,
        **kwargs,
    ) -> np.ndarray:
        """Return point forecasts as 1-D array."""
        ...

    @abstractmethod
    def predict_intervals(
        self,
        X_test: pd.DataFrame,
        confidence: float = 0.95,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) prediction interval arrays."""
        ...

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist the fitted model to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        logger.info(f"Model saved → {p}")

    @classmethod
    def load(cls, path: str) -> "BaseForecaster":
        """Load a persisted model."""
        obj = joblib.load(path)
        logger.info(f"Model loaded ← {path}")
        return obj

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, fitted={self.is_fitted})"
