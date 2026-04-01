"""
Prediction pipeline — generate 30-day forecasts from a trained model.

Steps:
1. Load trained model + metadata
2. Load latest data
3. Preprocess & engineer features
4. Generate multi-horizon predictions with intervals
5. Calculate FX exposure & risk
6. Save predictions
"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.data.ingestion import load_cashflows, load_fx_rates
from src.data.preprocessing import preprocess
from src.features.engineering import engineer_features
from src.models.base import BaseForecaster
from src.risk.fx_risk import calculate_fx_exposure, summarize_exposure


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_prediction_pipeline(
    config_path: str = "configs/config.yaml",
    data_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Dict:
    """
    Generate 30-day ahead forecasts and risk analysis.

    Returns
    -------
    Dict with keys: predictions_df, exposure_df, summary
    """
    config = load_config(config_path)

    if data_dir is None:
        data_dir = config["paths"]["data_raw"]
    if model_dir is None:
        model_dir = config["paths"]["models"]

    model_path = Path(model_dir)
    pred_dir = Path(config["paths"]["predictions"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load model + metadata
    # ------------------------------------------------------------------
    logger.info("Loading trained model")
    meta_path = model_path / "metadata.json"
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    model_file = model_path / f"{metadata['model_name']}_model.joblib"
    model = BaseForecaster.load(str(model_file))
    feature_names = metadata["feature_names"]
    horizons = metadata.get("horizons", list(range(1, 31)))

    # ------------------------------------------------------------------
    # 2. Load & preprocess latest data
    # ------------------------------------------------------------------
    logger.info("Loading and preprocessing data")
    cashflows = load_cashflows(f"{data_dir}/cashflows.csv")
    fx_rates = load_fx_rates(f"{data_dir}/fx_rates.csv")
    merged = preprocess(cashflows, fx_rates)

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    logger.info("Engineering features")
    featured = engineer_features(merged, config)

    # ------------------------------------------------------------------
    # 4. Generate predictions per entity-currency
    # ------------------------------------------------------------------
    logger.info("Generating 30-day forecasts")
    all_predictions = []

    group_cols = ["entity_id", "currency"]
    for (entity_id, currency), group in featured.groupby(group_cols):
        group = group.sort_values("date").reset_index(drop=True)

        if len(group) == 0:
            continue

        # Use the last available row as forecast origin
        origin = group.iloc[-1]
        origin_date = origin["date"]

        for h in horizons:
            # Build feature row for this horizon
            row = origin.copy()
            row["horizon"] = h

            # Target date calendar features
            target_date = origin_date + pd.Timedelta(days=h)
            # Skip weekends
            while target_date.weekday() >= 5:
                target_date += pd.Timedelta(days=1)

            row["target_dayofweek"] = target_date.weekday()
            row["target_month"] = target_date.month

            # Build feature DataFrame
            feature_row = pd.DataFrame([row])

            # Ensure all features exist
            for feat in feature_names:
                if feat not in feature_row.columns:
                    feature_row[feat] = 0

            X_pred = feature_row[feature_names]

            # Predict
            forecast = model.predict(X_pred)[0]
            lower_95, upper_95 = model.predict_intervals(X_pred, confidence=0.95)
            lower_80, upper_80 = model.predict_intervals(X_pred, confidence=0.80)

            all_predictions.append({
                "date": target_date,
                "entity_id": entity_id,
                "currency": currency,
                "horizon": h,
                "forecast": round(float(forecast), 2),
                "lower_95": round(float(lower_95[0]), 2),
                "upper_95": round(float(upper_95[0]), 2),
                "lower_80": round(float(lower_80[0]), 2),
                "upper_80": round(float(upper_80[0]), 2),
                "origin_date": origin_date,
            })

    predictions_df = pd.DataFrame(all_predictions)
    logger.info(f"Generated {len(predictions_df)} prediction rows")

    # ------------------------------------------------------------------
    # 5. FX exposure & risk
    # ------------------------------------------------------------------
    logger.info("Calculating FX exposure")
    exposure_df = calculate_fx_exposure(
        predictions_df, base_currency=config["fx"]["base_currency"], fx_rates=fx_rates
    )
    exposure_summary = summarize_exposure(exposure_df)

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    predictions_df.to_csv(pred_dir / "forecasts.csv", index=False)
    exposure_df.to_csv(pred_dir / "exposure.csv", index=False)
    exposure_summary.to_csv(pred_dir / "exposure_summary.csv", index=False)
    logger.info(f"Predictions saved to {pred_dir}")

    return {
        "predictions_df": predictions_df,
        "exposure_df": exposure_df,
        "exposure_summary": exposure_summary,
        "n_predictions": len(predictions_df),
    }


if __name__ == "__main__":
    result = run_prediction_pipeline()
    print(f"Generated {result['n_predictions']} predictions")
    print("\nExposure Summary:")
    print(result["exposure_summary"].to_string(index=False))
