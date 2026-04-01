"""
Training pipeline — end-to-end orchestration.

Steps:
1. Load raw data (synthetic or real)
2. Preprocess (align, impute, cap outliers, merge)
3. Engineer features
4. Prepare ML training data (direct multi-horizon)
5. Run walk-forward backtest across model candidates
6. Select best model
7. Retrain best model on full data
8. Persist model + metadata
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.data.ingestion import load_cashflows, load_fx_rates
from src.data.preprocessing import preprocess
from src.features.engineering import engineer_features, prepare_ml_data
from src.evaluation.backtesting import walk_forward_splits, backtest_ml_model
from src.models.ensemble import create_model, create_all_candidates, ModelSelector


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_training_pipeline(
    config_path: str = "configs/config.yaml",
    data_dir: Optional[str] = None,
) -> Dict:
    """
    Execute the full training pipeline.

    Returns
    -------
    Dict with keys: best_model_name, metrics, model_path, duration_s
    """
    start = time.time()
    config = load_config(config_path)

    if data_dir is None:
        data_dir = config["paths"]["data_raw"]

    model_dir = Path(config["paths"]["models"])
    model_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    logger.info("Step 1/7: Loading data")
    cashflows = load_cashflows(f"{data_dir}/cashflows.csv")
    fx_rates = load_fx_rates(f"{data_dir}/fx_rates.csv")

    # ------------------------------------------------------------------
    # 2. Preprocess
    # ------------------------------------------------------------------
    logger.info("Step 2/7: Preprocessing")
    merged = preprocess(cashflows, fx_rates)

    # Save processed data
    proc_dir = Path(config["paths"]["data_processed"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(proc_dir / "merged.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    logger.info("Step 3/7: Feature engineering")
    featured = engineer_features(merged, config)

    # ------------------------------------------------------------------
    # 4. Prepare ML training data
    # ------------------------------------------------------------------
    logger.info("Step 4/7: Preparing ML training data")
    horizons = list(range(1, config["forecasting"]["horizon"] + 1))
    X, y, feature_names = prepare_ml_data(featured, horizon_list=horizons)

    logger.info(f"Training data shape: X={X.shape}, y={y.shape}")
    logger.info(f"Features ({len(feature_names)}): {feature_names[:10]} ...")

    # ------------------------------------------------------------------
    # 5. Walk-forward backtest
    # ------------------------------------------------------------------
    logger.info("Step 5/7: Walk-forward backtesting")
    bt_config = config.get("backtesting", {})
    splits = walk_forward_splits(
        n_samples=len(X),
        n_splits=bt_config.get("n_splits", 5),
        test_size=bt_config.get("test_size", 30) * len(horizons),
        min_train_size=bt_config.get("min_train_size", 365) * len(horizons),
        strategy=bt_config.get("strategy", "expanding"),
    )

    # Only backtest ML models (statistical models are per-series, tested differently)
    ml_candidates = {
        name: cls
        for name, cls in create_all_candidates(config).items()
        if cls.model_type == "ml"
    }

    backtest_results = {}
    for name, model_instance in ml_candidates.items():
        logger.info(f"  Backtesting {name} ...")
        model_params = config.get("models", {}).get(name, {})
        model_class = type(model_instance)

        try:
            metrics = backtest_ml_model(
                model_class, model_params, X, y, splits, feature_names
            )
            backtest_results[name] = metrics
            logger.info(f"  {name}: MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}")
        except Exception as e:
            logger.error(f"  {name} backtest failed: {e}")

    # ------------------------------------------------------------------
    # 6. Model selection
    # ------------------------------------------------------------------
    logger.info("Step 6/7: Model selection")
    if not backtest_results:
        logger.warning("No backtest results — defaulting to lightgbm")
        best_name = "lightgbm"
    else:
        selector = ModelSelector(ml_candidates)
        best_name = selector.evaluate(backtest_results)

    # ------------------------------------------------------------------
    # 7. Retrain on full data & persist
    # ------------------------------------------------------------------
    logger.info(f"Step 7/7: Retraining {best_name} on full data and saving")
    best_model = create_model(best_name, config)
    best_model.fit(X[feature_names], y)

    model_path = model_dir / f"{best_name}_model.joblib"
    best_model.save(str(model_path))

    # Save metadata
    meta = {
        "model_name": best_name,
        "feature_names": feature_names,
        "training_samples": len(X),
        "backtest_metrics": backtest_results.get(best_name, {}),
        "all_backtest_results": backtest_results,
        "horizons": horizons,
        "timestamp": pd.Timestamp.now().isoformat(),
    }
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    duration = time.time() - start
    logger.info(f"✅ Training pipeline complete in {duration:.1f}s")

    return {
        "best_model_name": best_name,
        "metrics": backtest_results.get(best_name, {}),
        "model_path": str(model_path),
        "duration_s": round(duration, 1),
    }


if __name__ == "__main__":
    result = run_training_pipeline()
    print(json.dumps(result, indent=2, default=str))
