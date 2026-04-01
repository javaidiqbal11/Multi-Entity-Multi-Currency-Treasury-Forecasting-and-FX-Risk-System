# Multi-Entity Multi-Currency Treasury Forecasting & FX Risk System

A production-grade ML system that forecasts 30-day cash flows and FX exposure
across multiple entities and currencies.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (generate data → train → predict)
python scripts/run_pipeline.py

# 3. Launch the API
uvicorn api.main:app --reload --port 8000

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

## Architecture

```
Data Layer → Feature Engineering → Model Training → Prediction → Risk Layer
     ↓              ↓                    ↓              ↓            ↓
  Synthetic    Lags, Rolling,      Walk-Forward     30-day       FX Exposure
  + yfinance   Calendar, FX,      Backtest with    Forecasts    VaR, Scenarios
               Fourier, Regime    Model Selection  + Intervals
```

## Project Structure

```
├── configs/config.yaml        # All configuration
├── src/
│   ├── data/                  # Ingestion, synthetic generation, preprocessing
│   ├── features/              # Feature engineering pipeline
│   ├── models/                # ARIMA, ETS, XGBoost, LightGBM, Prophet
│   ├── evaluation/            # Metrics + walk-forward backtesting
│   ├── risk/                  # FX exposure, VaR, scenario analysis
│   ├── monitoring/            # Drift detection, retraining triggers
│   └── pipeline/              # Training + prediction orchestration
├── api/                       # FastAPI service
├── dashboard/                 # Streamlit dashboard
├── scripts/                   # CLI entry points
└── tests/                     # Test suite
```

## Models

| Model | Type | Strengths |
|-------|------|-----------|
| ARIMA/SARIMA | Statistical | Baseline, trend + seasonality |
| ETS | Statistical | Fast, decomposable |
| XGBoost | ML (Global) | Feature-rich, robust |
| LightGBM | ML (Global) | Fast, handles categoricals |
| Prophet | Hybrid | Multiple seasonalities |

## Key Design Decisions

- **Direct multi-horizon forecasting** with horizon-as-feature (avoids recursive error)
- **Walk-forward backtesting** (no random splits — prevents data leakage)
- **Quantile regression** for prediction intervals (distribution-free)
- **Global ML + local statistical** hybrid strategy
