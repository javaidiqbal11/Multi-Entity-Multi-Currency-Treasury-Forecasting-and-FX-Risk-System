"""
Synthetic data generator for multi-entity, multi-currency cash flows and FX rates.

Generates realistic financial data with:
- Weekly / monthly / quarterly seasonality
- Entity-specific cash-flow profiles
- Lump-sum transactions and payroll cycles
- Controlled missing-data injection
- FX rates via Ornstein-Uhlenbeck mean-reverting process
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger


# ---------------------------------------------------------------------------
# Cash-flow generation
# ---------------------------------------------------------------------------

def generate_entity_cashflows(
    entity_id: str,
    currencies: List[str],
    start_date: str,
    end_date: str,
    base_daily_inflow: float = 1_000_000,
    base_daily_outflow: float = 800_000,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate synthetic daily cash flows for one entity across its currencies."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)
    t = np.arange(n, dtype=float)

    records: List[dict] = []

    for currency in currencies:
        # Scale base amounts by currency magnitude
        scale = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79,
                 "JPY": 150.0, "INR": 83.0}.get(currency, 1.0)

        # --- Inflows ---
        trend_in = base_daily_inflow * scale * (1 + 0.05 * t / 252)

        weekly_w = np.array([0.80, 1.00, 1.10, 1.05, 0.95])
        weekly = np.array([weekly_w[d.weekday()] for d in dates])

        monthly = np.array([
            1.30 if d.day >= 25 else (0.85 if d.day <= 5 else 1.00)
            for d in dates
        ])

        quarterly = np.array([
            1.50 if (d.month % 3 == 0 and d.day >= 25) else 1.00
            for d in dates
        ])

        noise_in = rng.lognormal(0, 0.15, n)
        inflows = trend_in * weekly * monthly * quarterly * noise_in

        # Lump-sum large receivables (~every 60 bdays)
        n_lumps = max(1, n // 60)
        lump_idx = rng.choice(n, n_lumps, replace=False)
        inflows[lump_idx] *= rng.uniform(2.0, 5.0, n_lumps)

        # --- Outflows ---
        trend_out = base_daily_outflow * scale * (1 + 0.04 * t / 252)
        payroll = np.array([
            1.80 if d.day in (1, 15) else 1.00
            for d in dates
        ])
        noise_out = rng.lognormal(0, 0.12, n)
        outflows = trend_out * weekly * payroll * noise_out

        # Quarterly tax payments
        for d in dates:
            if d.month in (1, 4, 7, 10) and d.day <= 5:
                outflows[dates.get_loc(d)] *= 3.0

        net = inflows - outflows

        # Inject ~2 % missing values (inflow/outflow NaN, keep net for ground truth)
        missing = rng.random(n) < 0.02

        for i, date in enumerate(dates):
            records.append({
                "date": date,
                "entity_id": entity_id,
                "currency": currency,
                "inflow": np.nan if missing[i] else round(inflows[i], 2),
                "outflow": np.nan if missing[i] else round(outflows[i], 2),
                "net_cashflow": round(net[i], 2),
            })

    df = pd.DataFrame(records)
    logger.info(
        f"Generated {len(df)} rows for entity={entity_id}, "
        f"currencies={currencies}, missing={missing.sum()}"
    )
    return df


# ---------------------------------------------------------------------------
# FX rate generation  (Ornstein-Uhlenbeck)
# ---------------------------------------------------------------------------

def generate_fx_rates(
    pairs: Dict[str, Dict],
    start_date: str,
    end_date: str,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate FX rates using the Ornstein-Uhlenbeck process:
        dr = θ(μ − r) dt + σ dW
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)
    records: List[dict] = []

    for pair_name, params in pairs.items():
        mu = params["mu"]
        sigma = params["sigma"]
        theta = params["theta"]
        dt = 1.0 / 252.0

        rates = np.empty(n)
        rates[0] = mu * (1 + rng.normal(0, 0.005))

        for i in range(1, n):
            dW = rng.normal(0, np.sqrt(dt))
            rates[i] = rates[i - 1] + theta * (mu - rates[i - 1]) * dt + sigma * dW

        rates = np.maximum(rates, mu * 0.5)

        base_ccy = pair_name[:3]
        quote_ccy = pair_name[3:]

        for i, date in enumerate(dates):
            records.append({
                "date": date,
                "pair": pair_name,
                "base_currency": base_ccy,
                "quote_currency": quote_ccy,
                "rate": round(rates[i], 6),
            })

    df = pd.DataFrame(records)
    logger.info(f"Generated FX rates: {len(df)} rows, pairs={list(pairs.keys())}")
    return df


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def generate_all_data(config: dict, output_dir: str) -> Dict[str, pd.DataFrame]:
    """Generate all synthetic data according to config and persist to CSV."""
    import datetime as _dt

    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    start_date = (
        pd.Timestamp.today() - pd.Timedelta(days=config["forecasting"]["history_days"])
    ).strftime("%Y-%m-%d")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # --- Cash flows ---
    frames: List[pd.DataFrame] = []
    for idx, entity in enumerate(config["entities"]):
        df = generate_entity_cashflows(
            entity_id=entity["id"],
            currencies=entity["currencies"],
            start_date=start_date,
            end_date=end_date,
            base_daily_inflow=entity["daily_inflow_base"],
            base_daily_outflow=entity["daily_outflow_base"],
            seed=42 + idx,
        )
        frames.append(df)

    cashflows = pd.concat(frames, ignore_index=True)
    cashflows.to_csv(output / "cashflows.csv", index=False)
    logger.info(f"Saved cashflows → {output / 'cashflows.csv'}  ({len(cashflows)} rows)")

    # --- FX rates ---
    fx = generate_fx_rates(
        pairs=config["fx"]["pairs"],
        start_date=start_date,
        end_date=end_date,
        seed=99,
    )
    fx.to_csv(output / "fx_rates.csv", index=False)
    logger.info(f"Saved FX rates  → {output / 'fx_rates.csv'}  ({len(fx)} rows)")

    return {"cashflows": cashflows, "fx_rates": fx}
