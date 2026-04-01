"""
Data ingestion utilities.

Supports:
- Fetching live FX rates from Yahoo Finance (yfinance)
- Loading persisted CSV data from disk
- Basic schema validation on load
"""

import pandas as pd
from pathlib import Path
from typing import List, Optional
from loguru import logger


# ---------------------------------------------------------------------------
# Yahoo Finance FX ingestion
# ---------------------------------------------------------------------------

def fetch_fx_rates_yfinance(
    tickers: List[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Download FX spot rates from Yahoo Finance.

    Parameters
    ----------
    tickers : list of str
        Yahoo Finance ticker symbols, e.g. ["EURUSD=X", "GBPUSD=X"].
    start_date, end_date : str
        Date range in YYYY-MM-DD format.

    Returns
    -------
    pd.DataFrame with columns [date, pair, rate].
    """
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed — skipping live FX fetch")
        return pd.DataFrame()

    frames = []
    for ticker in tickers:
        logger.info(f"Fetching {ticker} from yfinance …")
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            logger.warning(f"No data returned for {ticker}")
            continue

        df = (
            data[["Close"]]
            .reset_index()
            .rename(columns={"Date": "date", "Close": "rate"})
        )
        # Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

        pair_name = ticker.replace("=X", "")
        df["pair"] = pair_name
        frames.append(df[["date", "pair", "rate"]])

    if not frames:
        return pd.DataFrame(columns=["date", "pair", "rate"])

    result = pd.concat(frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    logger.info(f"Fetched {len(result)} FX rows from yfinance")
    return result


# ---------------------------------------------------------------------------
# CSV loaders with validation
# ---------------------------------------------------------------------------

CASHFLOW_SCHEMA = {"date", "entity_id", "currency", "inflow", "outflow", "net_cashflow"}
FX_SCHEMA = {"date", "pair", "rate"}


def load_cashflows(filepath: str) -> pd.DataFrame:
    """Load cash-flow CSV and validate schema."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Cash-flow file not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    missing = CASHFLOW_SCHEMA - set(df.columns)
    if missing:
        raise ValueError(f"Cash-flow CSV missing columns: {missing}")

    df.sort_values(["entity_id", "currency", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Loaded cashflows: {len(df)} rows from {path.name}")
    return df


def load_fx_rates(filepath: str) -> pd.DataFrame:
    """Load FX-rate CSV and validate schema."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"FX file not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    missing = FX_SCHEMA - set(df.columns)
    if missing:
        raise ValueError(f"FX CSV missing columns: {missing}")

    df.sort_values(["pair", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Loaded FX rates: {len(df)} rows from {path.name}")
    return df
