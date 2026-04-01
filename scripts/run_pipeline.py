"""
Master pipeline script — generates data, trains models, and runs predictions.

Usage:
    python scripts/run_pipeline.py                    # Full pipeline
    python scripts/run_pipeline.py --step generate    # Data generation only
    python scripts/run_pipeline.py --step train       # Training only
    python scripts/run_pipeline.py --step predict     # Prediction only
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import yaml
from loguru import logger

# Configure logging
log_dir = project_root / "logs"
log_dir.mkdir(exist_ok=True)
logger.add(log_dir / "pipeline.log", rotation="10 MB", level="INFO")


def load_config() -> dict:
    config_path = project_root / "configs" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def step_generate(config: dict) -> None:
    """Generate synthetic cash-flow and FX data."""
    from src.data.synthetic import generate_all_data

    output_dir = project_root / config["paths"]["data_raw"]
    logger.info(f"Generating synthetic data → {output_dir}")
    generate_all_data(config, str(output_dir))
    logger.info("✅ Data generation complete")


def step_train(config: dict) -> dict:
    """Run the training pipeline."""
    from src.pipeline.training import run_training_pipeline

    config_path = str(project_root / "configs" / "config.yaml")
    result = run_training_pipeline(config_path=config_path,
                                   data_dir=str(project_root / config["paths"]["data_raw"]))
    return result


def step_predict(config: dict) -> dict:
    """Run the prediction pipeline."""
    from src.pipeline.prediction import run_prediction_pipeline

    config_path = str(project_root / "configs" / "config.yaml")
    result = run_prediction_pipeline(
        config_path=config_path,
        data_dir=str(project_root / config["paths"]["data_raw"]),
        model_dir=str(project_root / config["paths"]["models"]),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Treasury Forecasting Pipeline")
    parser.add_argument(
        "--step",
        choices=["generate", "train", "predict", "all"],
        default="all",
        help="Which pipeline step to run (default: all)",
    )
    args = parser.parse_args()

    config = load_config()

    if args.step in ("generate", "all"):
        logger.info("=" * 60)
        logger.info("STEP 1: GENERATING SYNTHETIC DATA")
        logger.info("=" * 60)
        step_generate(config)

    if args.step in ("train", "all"):
        logger.info("=" * 60)
        logger.info("STEP 2: TRAINING MODELS")
        logger.info("=" * 60)
        result = step_train(config)
        logger.info(f"Training result: {result}")

    if args.step in ("predict", "all"):
        logger.info("=" * 60)
        logger.info("STEP 3: GENERATING PREDICTIONS")
        logger.info("=" * 60)
        result = step_predict(config)
        logger.info(f"Prediction result: n_predictions={result['n_predictions']}")

    logger.info("🎉 Pipeline complete!")


if __name__ == "__main__":
    main()
