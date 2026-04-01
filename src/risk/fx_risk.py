"""
FX Exposure & Risk Layer.

Provides:
- Net FX exposure calculation per currency
- Value-at-Risk (VaR) via historical simulation
- Scenario analysis (currency shock what-ifs)
- Hedge recommendation sizing

Why this matters: Treasury teams need to know not just *what* cash flows
will be, but *how much currency risk* they carry and *what happens* if
rates move adversely.  This layer converts forecasts into actionable
risk metrics that drive hedge decisions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from loguru import logger


# ===================================================================
# FX Exposure Calculation
# ===================================================================

def calculate_fx_exposure(
    forecasts: pd.DataFrame,
    base_currency: str = "USD",
    fx_rates: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Calculate net FX exposure per entity per currency.

    FX exposure = forecasted net cash flow in foreign currency
    converted to base currency at current spot rate.

    Parameters
    ----------
    forecasts : DataFrame
        Must have: entity_id, currency, date, forecast
    base_currency : str
        Reporting currency (exposures measured against this)
    fx_rates : DataFrame or None
        Latest FX rates with columns [pair, rate]

    Returns
    -------
    DataFrame with exposure in base currency and local currency.
    """
    df = forecasts.copy()

    # Build rate lookup from latest FX rates
    rate_map = {}
    if fx_rates is not None and len(fx_rates) > 0:
        latest = fx_rates.sort_values("date").groupby("pair").last().reset_index()
        for _, row in latest.iterrows():
            rate_map[row["pair"]] = row["rate"]

    # Default rates if not provided
    default_rates = {
        "EURUSD": 1.08, "GBPUSD": 1.27,
        "USDJPY": 150.0, "USDINR": 83.5,
    }
    for k, v in default_rates.items():
        rate_map.setdefault(k, v)

    def _to_base(row):
        ccy = row["currency"]
        if ccy == base_currency:
            return row["forecast"]

        # Try direct pair
        pair = f"{ccy}{base_currency}"
        if pair in rate_map:
            return row["forecast"] * rate_map[pair]

        # Try inverse
        inv_pair = f"{base_currency}{ccy}"
        if inv_pair in rate_map:
            return row["forecast"] / rate_map[inv_pair]

        logger.warning(f"No rate for {ccy}/{base_currency}, using 1.0")
        return row["forecast"]

    df["exposure_base_ccy"] = df.apply(_to_base, axis=1)
    df["exposure_local_ccy"] = df["forecast"]

    logger.info(f"FX exposure calculated for {df['entity_id'].nunique()} entities")
    return df


def summarize_exposure(exposure_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate exposure by currency across entities."""
    summary = (
        exposure_df
        .groupby("currency")
        .agg(
            total_local=("exposure_local_ccy", "sum"),
            total_base=("exposure_base_ccy", "sum"),
            n_entities=("entity_id", "nunique"),
            avg_daily=("exposure_base_ccy", "mean"),
        )
        .reset_index()
        .sort_values("total_base", key=abs, ascending=False)
    )
    return summary


# ===================================================================
# Value-at-Risk (Historical Simulation)
# ===================================================================

def calculate_var(
    fx_returns: pd.Series,
    exposure: float,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> Dict[str, float]:
    """
    Calculate VaR using historical simulation.

    VaR = exposure × percentile of historical return distribution
    scaled by sqrt(horizon) for multi-day VaR.

    Parameters
    ----------
    fx_returns : Series
        Historical daily log-returns for one FX pair.
    exposure : float
        Net exposure in base currency.
    confidence : float
        Confidence level (e.g. 0.95 for 95% VaR).
    horizon_days : int
        Holding period in days (sqrt-of-time scaling).

    Returns
    -------
    Dict with var, cvar (expected shortfall), and exposure.
    """
    returns = fx_returns.dropna().values

    # Scale to horizon
    scale = np.sqrt(horizon_days)
    scaled = returns * scale

    # VaR at confidence level
    var_pct = np.percentile(scaled, (1 - confidence) * 100)
    var_amount = abs(exposure * var_pct)

    # CVaR (Expected Shortfall) — average loss beyond VaR
    tail = scaled[scaled <= var_pct]
    cvar_pct = np.mean(tail) if len(tail) > 0 else var_pct
    cvar_amount = abs(exposure * cvar_pct)

    return {
        "var_pct": abs(var_pct),
        "var_amount": var_amount,
        "cvar_pct": abs(cvar_pct),
        "cvar_amount": cvar_amount,
        "exposure": exposure,
        "confidence": confidence,
        "horizon_days": horizon_days,
    }


# ===================================================================
# Scenario Analysis
# ===================================================================

def run_scenarios(
    exposure_df: pd.DataFrame,
    scenarios: List[Dict],
    base_currency: str = "USD",
) -> pd.DataFrame:
    """
    Apply FX shock scenarios to exposure and compute impact.

    Each scenario defines percentage shocks per currency pair.
    Output shows the P&L impact of each scenario.
    """
    results = []

    for scenario in scenarios:
        name = scenario["name"]
        shocks = scenario["shocks"]

        total_impact = 0.0
        details = {"scenario": name}

        for ccy, group_df in exposure_df.groupby("currency"):
            if ccy == base_currency:
                continue

            exposure = group_df["exposure_base_ccy"].sum()

            # Find applicable shock
            pair_key = f"{ccy}{base_currency}"
            inv_key = f"{base_currency}{ccy}"

            shock = shocks.get(pair_key, shocks.get(inv_key, 0.0))

            # For inverse pairs (USDJPY), a positive shock means USD
            # strengthens → foreign currency weakens → exposure loses value
            if inv_key in shocks and pair_key not in shocks:
                # e.g. USDJPY +5 means JPY weakens
                impact = -exposure * (shock / 100) if abs(shock) < 1 else -exposure * (shock / shocks.get(inv_key, 150))
            else:
                impact = exposure * shock

            details[f"{ccy}_exposure"] = exposure
            details[f"{ccy}_shock"] = shock
            details[f"{ccy}_impact"] = impact
            total_impact += impact

        details["total_impact"] = total_impact
        results.append(details)

    result_df = pd.DataFrame(results)
    logger.info(f"Scenario analysis: {len(scenarios)} scenarios evaluated")
    return result_df


# ===================================================================
# Hedge Recommendation
# ===================================================================

def hedge_recommendation(
    exposure_summary: pd.DataFrame,
    var_results: Dict[str, Dict],
    threshold_pct: float = 0.02,
) -> pd.DataFrame:
    """
    Generate hedge recommendations based on exposure and VaR.

    Rule: Hedge if VaR exceeds threshold % of total exposure.
    Recommended hedge ratio = min(1.0, VaR / threshold).
    """
    recs = []
    for _, row in exposure_summary.iterrows():
        ccy = row["currency"]
        exposure = abs(row["total_base"])

        if ccy in var_results:
            var_info = var_results[ccy]
            var_amt = var_info["var_amount"]
            hedge_ratio = min(1.0, var_amt / (exposure * threshold_pct + 1e-8))
            hedge_amount = exposure * hedge_ratio
            action = "HEDGE" if hedge_ratio > 0.3 else "MONITOR"
        else:
            hedge_ratio = 0.0
            hedge_amount = 0.0
            action = "NO_DATA"

        recs.append({
            "currency": ccy,
            "net_exposure_base": row["total_base"],
            "hedge_ratio": round(hedge_ratio, 3),
            "hedge_amount": round(hedge_amount, 2),
            "action": action,
        })

    return pd.DataFrame(recs)
