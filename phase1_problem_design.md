# Phase 1: Problem Design — Treasury Forecasting & FX Risk System

---

## 1. Business Problem Framing

### What is Treasury Cash Flow Forecasting?

A multinational corporation operates across **multiple legal entities** (subsidiaries, branches) in **multiple currencies** (USD, EUR, GBP, INR, JPY, etc.). The **Treasury function** is responsible for:

| Responsibility | What Goes Wrong Without Forecasting |
|---|---|
| **Liquidity management** | Cash shortfalls → emergency borrowing at punitive rates |
| **FX exposure management** | Unhedged currency exposure → P&L volatility from rate swings |
| **Working capital optimization** | Excess idle cash → opportunity cost; deficit → operational risk |
| **Hedge planning** | Mis-timed or mis-sized hedges → wasted premium or residual risk |
| **Regulatory compliance** | Inaccurate intercompany positions → transfer pricing violations |

### Why ML Over Traditional Methods?

Traditional treasury teams use **spreadsheet-based models** — static rules, manual adjustments, and single-point estimates. These fail because:

1. **Scale**: 10 entities × 5 currencies × 30 days = **1,500 forecast points**. Manual approaches don't scale.
2. **Non-linearity**: Cash flows depend on seasonality, payment cycles, FX movements, and macro conditions — relationships too complex for linear heuristics.
3. **Uncertainty quantification**: Spreadsheets give point estimates. Treasury needs **prediction intervals** to size hedges and liquidity buffers.
4. **Adaptability**: Regime shifts (COVID, rate hikes, geopolitical shocks) invalidate static rules. ML models can retrain and adapt.

> [!IMPORTANT]
> **The core value proposition**: Replace reactive treasury management with **proactive, data-driven decisions** — reducing borrowing costs, hedge waste, and FX losses.

---

## 2. Inputs, Outputs & Constraints

### 2.1 Inputs

| Category | Data | Source | Granularity |
|---|---|---|---|
| **Cash flows** | Inflows (receivables, revenue) & outflows (payables, payroll, taxes) | ERP / synthetic | Daily per entity per currency |
| **FX rates** | Spot rates, forward rates | yfinance / ECB / synthetic | Daily |
| **Calendar features** | Day of week, month, quarter, holidays | Derived | Daily |
| **Macro indicators** | Interest rates, inflation, PMI | FRED / World Bank | Monthly (interpolated) |
| **Entity metadata** | Entity ID, base currency, industry sector | Static config | Per entity |

### 2.2 Outputs

| Output | Shape | Consumer |
|---|---|---|
| **30-day cash flow forecast** | Per entity, per currency, per day | Treasury desk, liquidity planning |
| **Prediction intervals** (80%, 95%) | Same granularity | Hedge sizing, buffer calculation |
| **FX exposure summary** | Per currency pair, aggregated | FX desk, CFO reporting |
| **Risk scenarios** | Stressed cash positions under FX shocks | Risk committee |

### 2.3 Constraints

| Constraint | Implication |
|---|---|
| **Forecast horizon**: 30 calendar days | Multi-step ahead forecasting; error compounds |
| **Update frequency**: Daily batch + on-demand API | Need both batch pipeline and real-time serving |
| **Latency**: < 5 seconds for API response | Rules out heavy ensemble or online training at inference |
| **Data availability**: 2–3 years of history per entity | Limits deep learning; favors gradient boosting + statistical models |
| **Interpretability**: Treasury teams must trust outputs | Need feature importance, forecast decomposition |
| **Regulatory**: Audit trail for hedge decisions | Model versioning, prediction logging |

---

## 3. Real-World Challenges

### 3.1 Missing & Irregular Data

```
Problem:
- Weekends/holidays → no FX data, no cash flows
- Entity-level gaps → delayed ERP syncs, late invoice posting
- Currency pairs with thin liquidity → sparse tick data

Impact:
- Naive forward-fill introduces look-ahead bias
- Missing weekends create artificial 3-day gaps that confuse lag features

Our Approach:
- Business-day alignment (skip weekends, don't interpolate them)
- Forward-fill with decay for FX (last known rate degrades in value)
- Flag missing values as a feature (missingness is informative)
```

### 3.2 Non-Stationarity

```
Problem:
- Cash flow levels shift due to business growth, M&A, new contracts
- FX rate dynamics change with monetary policy regimes
- Seasonal patterns evolve (e.g., Q4 spending shifting earlier)

Impact:
- Models trained on old distributions fail silently
- Statistical tests (ADF) pass on training data but fail on recent data

Our Approach:
- Differencing / returns instead of levels for FX
- Rolling normalization (z-score within trailing window)
- Regime detection features (hidden Markov indicators)
- Monitoring for distribution shift (PSI, KS-test)
```

### 3.3 Regime Shifts & Tail Events

```
Problem:
- COVID lockdowns → cash flow collapse in weeks
- Central bank rate hikes → FX regime change
- Geopolitical shocks → sudden currency devaluation

Impact:
- Models trained on "normal" data underperform catastrophically
- Standard confidence intervals are too narrow during crises

Our Approach:
- Regime indicator features (VIX level, rate change velocity)
- Quantile regression for asymmetric uncertainty
- Scenario analysis layer (manual stress tests on top of ML)
- Short retraining windows to adapt faster
```

### 3.4 Multi-Entity Heterogeneity

```
Problem:
- Entity A (manufacturing) has lumpy quarterly payments
- Entity B (SaaS) has smooth monthly recurring revenue
- Entity C (trading) has high-frequency, volatile cash flows

Impact:
- A single global model may average out entity-specific patterns
- Pure local models waste data from similar entities

Our Approach:
- Hierarchical modeling strategy:
  → Global model with entity embeddings (LightGBM with entity features)
  → Local fine-tuning for entities with sufficient data
  → Fallback to global model for new/sparse entities
```

---

## 4. Success Metrics — Aligned with Financial Impact

### 4.1 Statistical Metrics (Model Quality)

| Metric | What It Measures | Target |
|---|---|---|
| **MAE** | Average absolute forecast error | < 5% of mean daily cash flow |
| **RMSE** | Penalizes large errors (critical for tail events) | < 8% of mean daily cash flow |
| **MAPE** | Percentage error (interpretable for business) | < 10% across entities |
| **Quantile Coverage** | % of actuals within prediction interval | 80% CI covers ≥ 78% of actuals |
| **Winkler Score** | Interval sharpness + coverage combined | Lower is better |

### 4.2 Financial Metrics (Business Impact)

| Metric | What It Measures | Why It Matters |
|---|---|---|
| **Liquidity buffer accuracy** | Forecast vs actual minimum cash position | Over-buffering = opportunity cost; under-buffering = emergency borrowing |
| **Hedge efficiency** | % of FX exposure correctly hedged | Under-hedge = FX loss; over-hedge = premium waste |
| **Cost of forecast error** | $ impact of MAE on borrowing/hedge decisions | Converts model error to financial language for CFO |
| **Directional accuracy** | % of days where predicted direction matches actual | Critical for timing hedge entry/exit |

### 4.3 Operational Metrics (Production Health)

| Metric | What It Measures | Target |
|---|---|---|
| **Prediction latency** | API response time | p99 < 5s |
| **Data freshness** | Lag between event and feature availability | < 4 hours |
| **Model staleness** | Days since last retrain | < 30 days |
| **Drift detection rate** | % of drift alerts that are true positives | > 80% |

> [!TIP]
> **INTERVIEW INSIGHT**: When asked "how did you measure success?", never start with RMSE. Start with the **business metric** (hedge efficiency, liquidity buffer accuracy), then explain how RMSE/MAE connect to it. This signals you think like a senior engineer, not a Kaggle competitor.

---

## 5. Scope Decisions & Tradeoffs

| Decision | Choice | Why | Alternative Considered |
|---|---|---|---|
| Forecast granularity | **Daily** | Treasury needs daily liquidity visibility | Weekly (too coarse for cash management) |
| Forecast horizon | **30 days** | Aligns with hedge tenor and month-end close | 7-day (too short for planning), 90-day (too noisy) |
| Model strategy | **Global + local hybrid** | Balances data efficiency with entity specificity | Pure local (data-starved), pure global (loses nuance) |
| Uncertainty method | **Quantile regression + conformal** | Distribution-free, no normality assumption | Bayesian (too slow), bootstrapping (computationally heavy) |
| FX data source | **yfinance + synthetic** | Free, reliable for major pairs | Bloomberg API (expensive, overkill for project scope) |
| Primary evaluation | **Walk-forward backtest** | Simulates production; no future leakage | k-fold (invalid for time series) |

---

## 6. System Boundary — What's In and Out of Scope

### In Scope
- ✅ 30-day daily cash flow forecasting per entity per currency
- ✅ FX exposure aggregation and scenario analysis
- ✅ Prediction intervals (probabilistic forecasting)
- ✅ FastAPI serving + batch pipeline
- ✅ Monitoring dashboard (Streamlit)
- ✅ Walk-forward backtesting framework

### Out of Scope (for now)
- ❌ Real-time streaming (Kafka/Flink) — batch is sufficient for daily treasury
- ❌ Automated hedge execution — requires broker integration, compliance
- ❌ Deep learning (Transformer, N-BEATS) — insufficient data for 2–3 year history
- ❌ Multi-tenant SaaS deployment — single-tenant is sufficient for demo

> [!NOTE]
> **INTERVIEW INSIGHT**: Knowing what to exclude is as important as what to include. If asked "why no deep learning?", the answer is: "With 2–3 years of daily data (~750 samples per entity), gradient boosting and statistical models significantly outperform neural architectures. Deep learning needs 10K+ samples or transfer learning, neither of which applies here."

---

## 7. Data Flow — High-Level

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  ERP / APIs  │────▶│  Data Layer  │────▶│  Feature Eng  │
│  (raw data)  │     │  (ingest,    │     │  (lags, roll, │
│              │     │   validate)  │     │   seasonal)   │
└──────────────┘     └──────────────┘     └──────────────┘
                                                 │
                          ┌──────────────────────┘
                          ▼
                    ┌──────────────┐     ┌──────────────┐
                    │  Model Layer │────▶│  Evaluation   │
                    │  (train,     │     │  (backtest,   │
                    │   predict)   │     │   metrics)    │
                    └──────────────┘     └──────────────┘
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
      ┌──────────┐ ┌──────────┐ ┌──────────────┐
      │ FastAPI  │ │  Batch   │ │  Dashboard   │
      │ (on-dem) │ │ (sched)  │ │  (Streamlit) │
      └──────────┘ └──────────┘ └──────────────┘
```

---

## 8. Next Step — Phase 2: System Architecture

In Phase 2, we will:
1. Design the full system architecture with component interactions
2. Select specific technologies with justification
3. Define data contracts between layers
4. Plan the deployment topology

---

> [!IMPORTANT]
> **Confirm to proceed to Phase 2**, or flag any changes to:
> - Scope (entities, currencies, horizon)
> - Constraints (latency, data volume)
> - Success criteria (metrics, targets)
