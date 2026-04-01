"""
Streamlit Dashboard — Treasury Forecasting & FX Risk.

Sections:
1. Forecast Overview — entity/currency selector, 30-day chart with intervals
2. FX Exposure — aggregated exposure by currency
3. Model Performance — backtest metrics comparison
4. Risk Scenarios — impact of FX shocks
5. Monitoring — drift indicators and model health
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yaml


# ===================================================================
# Config & data loading
# ===================================================================

@st.cache_data
def load_config():
    config_path = Path("configs/config.yaml")
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


@st.cache_data
def load_predictions():
    config = load_config()
    pred_dir = Path(config.get("paths", {}).get("predictions", "artifacts/predictions"))
    fpath = pred_dir / "forecasts.csv"
    if fpath.exists():
        return pd.read_csv(fpath, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_data
def load_actuals():
    config = load_config()
    proc_dir = Path(config.get("paths", {}).get("data_processed", "data/processed"))
    fpath = proc_dir / "merged.csv"
    if fpath.exists():
        return pd.read_csv(fpath, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_data
def load_exposure():
    config = load_config()
    pred_dir = Path(config.get("paths", {}).get("predictions", "artifacts/predictions"))
    fpath = pred_dir / "exposure_summary.csv"
    if fpath.exists():
        return pd.read_csv(fpath)
    return pd.DataFrame()


@st.cache_data
def load_model_metadata():
    config = load_config()
    model_dir = Path(config.get("paths", {}).get("models", "artifacts/models"))
    fpath = model_dir / "metadata.json"
    if fpath.exists():
        with open(fpath) as f:
            return json.load(f)
    return {}


# ===================================================================
# Page config
# ===================================================================

st.set_page_config(
    page_title="Treasury Forecast Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main > div { padding-top: 1rem; }
    .stMetric > div { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1rem; border-radius: 10px; border: 1px solid #0f3460; }
    .stMetric label { color: #a3bffa !important; }
    .stMetric > div > div > div { color: #e2e8f0 !important; }
    h1 { color: #60a5fa; }
    h2, h3 { color: #93c5fd; }
    .stSidebar { background: #0f172a; }
</style>
""", unsafe_allow_html=True)


# ===================================================================
# Sidebar
# ===================================================================

st.sidebar.title("💰 Treasury Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Forecast Overview", "💹 FX Exposure", "🏆 Model Performance",
     "⚡ Risk Scenarios", "🔍 Monitoring"],
)

predictions = load_predictions()
actuals = load_actuals()
exposure = load_exposure()
metadata = load_model_metadata()
config = load_config()


# ===================================================================
# Page 1: Forecast Overview
# ===================================================================

if page == "📊 Forecast Overview":
    st.title("📊 30-Day Cash Flow Forecast")

    if predictions.empty:
        st.warning("No predictions found. Run the pipeline first.")
        st.code("python scripts/run_pipeline.py", language="bash")
        st.stop()

    col1, col2 = st.columns(2)
    entities = sorted(predictions["entity_id"].unique())
    entity = col1.selectbox("Entity", entities)

    currencies = sorted(predictions[predictions["entity_id"] == entity]["currency"].unique())
    currency = col2.selectbox("Currency", currencies)

    # Filter
    mask = (predictions["entity_id"] == entity) & (predictions["currency"] == currency)
    df_pred = predictions[mask].sort_values("horizon")

    if df_pred.empty:
        st.info("No forecasts for this combination.")
        st.stop()

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Daily Forecast", f"{df_pred['forecast'].mean():,.0f}")
    c2.metric("30-Day Total", f"{df_pred['forecast'].sum():,.0f}")
    c3.metric("Max Forecast", f"{df_pred['forecast'].max():,.0f}")
    c4.metric("Min Forecast", f"{df_pred['forecast'].min():,.0f}")

    # Forecast chart with confidence intervals
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_pred["date"], y=df_pred["upper_95"],
        mode="lines", line=dict(width=0), showlegend=False,
        name="Upper 95%",
    ))
    fig.add_trace(go.Scatter(
        x=df_pred["date"], y=df_pred["lower_95"],
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(99, 102, 241, 0.15)",
        name="95% Interval",
    ))
    fig.add_trace(go.Scatter(
        x=df_pred["date"], y=df_pred["upper_80"],
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=df_pred["date"], y=df_pred["lower_80"],
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(99, 102, 241, 0.30)",
        name="80% Interval",
    ))
    fig.add_trace(go.Scatter(
        x=df_pred["date"], y=df_pred["forecast"],
        mode="lines+markers", name="Forecast",
        line=dict(color="#6366f1", width=2.5),
        marker=dict(size=4),
    ))

    # Overlay recent actuals
    if not actuals.empty:
        act_mask = (actuals["entity_id"] == entity) & (actuals["currency"] == currency)
        act = actuals[act_mask].sort_values("date").tail(60)
        if not act.empty:
            fig.add_trace(go.Scatter(
                x=act["date"], y=act["net_cashflow"],
                mode="lines", name="Actual (recent)",
                line=dict(color="#f59e0b", width=2, dash="dot"),
            ))

    fig.update_layout(
        title=f"Cash Flow Forecast — {entity} / {currency}",
        xaxis_title="Date", yaxis_title="Net Cash Flow",
        template="plotly_dark",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Data table
    with st.expander("📋 Forecast Data"):
        st.dataframe(df_pred[["date", "horizon", "forecast", "lower_80", "upper_80",
                              "lower_95", "upper_95"]].reset_index(drop=True))


# ===================================================================
# Page 2: FX Exposure
# ===================================================================

elif page == "💹 FX Exposure":
    st.title("💹 FX Exposure Summary")

    if exposure.empty:
        st.warning("No exposure data. Run the prediction pipeline first.")
        st.stop()

    # Summary metrics
    total_exposure = exposure["total_base"].abs().sum()
    n_currencies = len(exposure)
    max_exposure_ccy = exposure.loc[exposure["total_base"].abs().idxmax(), "currency"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Gross Exposure (USD)", f"${total_exposure:,.0f}")
    c2.metric("Currencies", n_currencies)
    c3.metric("Largest Exposure", max_exposure_ccy)

    # Bar chart
    fig = px.bar(
        exposure, x="currency", y="total_base",
        color="total_base",
        color_continuous_scale=["#ef4444", "#fbbf24", "#22c55e"],
        title="Net Exposure by Currency (in Base CCY)",
        labels={"total_base": "Exposure (USD)", "currency": "Currency"},
    )
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Exposure Detail")
    st.dataframe(exposure)


# ===================================================================
# Page 3: Model Performance
# ===================================================================

elif page == "🏆 Model Performance":
    st.title("🏆 Model Performance & Comparison")

    if not metadata:
        st.warning("No model metadata found.")
        st.stop()

    st.subheader(f"Best Model: `{metadata.get('model_name', 'N/A')}`")

    # Current model metrics
    bt = metadata.get("backtest_metrics", {})
    if bt:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{bt.get('mae', 0):,.2f}")
        c2.metric("RMSE", f"{bt.get('rmse', 0):,.2f}")
        c3.metric("MAPE", f"{bt.get('mape', 0):.2f}%")
        c4.metric("Coverage 95%", f"{bt.get('coverage_95', 0):.1f}%")

    # All model comparison
    all_results = metadata.get("all_backtest_results", {})
    if all_results:
        st.subheader("Model Comparison")
        comp_df = pd.DataFrame(all_results).T
        comp_cols = ["mae", "rmse", "mape", "coverage_95"]
        available_cols = [c for c in comp_cols if c in comp_df.columns]
        if available_cols:
            st.dataframe(comp_df[available_cols].style.highlight_min(axis=0, color="#22c55e"))

            # Radar-style bar chart
            fig = go.Figure()
            for model_name in comp_df.index:
                fig.add_trace(go.Bar(
                    name=model_name,
                    x=available_cols,
                    y=comp_df.loc[model_name, available_cols].values,
                ))
            fig.update_layout(
                barmode="group", template="plotly_dark",
                title="Model Comparison — Backtest Metrics", height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Training Details")
    st.json({
        "training_samples": metadata.get("training_samples"),
        "n_features": len(metadata.get("feature_names", [])),
        "timestamp": metadata.get("timestamp"),
    })


# ===================================================================
# Page 4: Risk Scenarios
# ===================================================================

elif page == "⚡ Risk Scenarios":
    st.title("⚡ FX Risk Scenario Analysis")

    scenarios = config.get("risk", {}).get("scenarios", [])
    if not scenarios:
        st.info("No scenarios configured.")
        st.stop()

    for scenario in scenarios:
        with st.expander(f"📌 {scenario['name']}", expanded=True):
            shocks = scenario["shocks"]

            # Shock visualization
            pairs = list(shocks.keys())
            values = list(shocks.values())

            colors = ["#ef4444" if v < 0 else "#22c55e" for v in values]

            fig = go.Figure(go.Bar(
                x=pairs, y=values,
                marker_color=colors,
                text=[f"{v:+.2f}" for v in values],
                textposition="outside",
            ))
            fig.update_layout(
                title=f"Scenario: {scenario['name']}",
                yaxis_title="Shock Magnitude",
                template="plotly_dark", height=300,
            )
            st.plotly_chart(fig, use_container_width=True)


# ===================================================================
# Page 5: Monitoring
# ===================================================================

elif page == "🔍 Monitoring":
    st.title("🔍 Model Monitoring")

    if metadata:
        st.subheader("Model Health")
        train_time = metadata.get("timestamp", "Unknown")
        st.info(f"Last trained: **{train_time}**")

        bt = metadata.get("backtest_metrics", {})
        if bt:
            mae_val = bt.get("mae", 0)
            status = "✅ Healthy" if mae_val < 100000 else "⚠️ Degraded"
            st.metric("Model Status", status)
            st.metric("Current MAE", f"{mae_val:,.2f}")

    st.subheader("Monitoring Thresholds")
    mon_config = config.get("monitoring", {})
    st.json(mon_config)

    st.markdown("""
    ### Retraining Triggers
    The system will recommend retraining when ANY of these conditions are met:
    1. **Performance degradation** > 15% above baseline MAE
    2. **Feature drift** > 20% of features show PSI ≥ 0.20
    3. **Model staleness** > 30 days since last training
    """)
