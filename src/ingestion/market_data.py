"""
Market Data Ingestion — Yahoo Finance BTC-USD
================================================
Downloads daily OHLCV data for BTC-USD from Yahoo Finance,
normalizes columns, validates the response, and caches to disk.
"""

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.config import (
    BTC_TICKER,
    DATA_END_DATE,
    DATA_START_DATE,
    RAW_DATA_DIR,
    RAW_MARKET_FILE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def fetch_market_data(
    ticker: str = BTC_TICKER,
    start: str = DATA_START_DATE,
    end: str | None = DATA_END_DATE,
) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance.

    Downloads BTC-USD historical data, validates the response,
    normalizes column names, and caches the result to disk as CSV.

    Args:
        ticker: Yahoo Finance ticker symbol. Defaults to ``BTC_TICKER``.
        start: Start date string in ``YYYY-MM-DD`` format.
        end: End date string in ``YYYY-MM-DD`` format.
            ``None`` means use the current date.

    Returns:
        A ``pd.DataFrame`` with columns
        ``[date, open, high, low, close, volume]`` indexed by ``date``.

    Raises:
        ValueError: If the downloaded data is empty or has no valid rows.
    """
    t0 = time.time()
    logger.info(
        "Fetching market data: ticker=%s, start=%s, end=%s", ticker, start, end
    )

    try:
        df: pd.DataFrame = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        logger.error("yfinance download failed: %s", exc)
        raise

    # ------------------------------------------------------------------
    # Flatten MultiIndex columns produced by yf.download for a single
    # ticker (e.g. ('Close', 'BTC-USD') → 'Close')
    # ------------------------------------------------------------------
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        logger.info("Flattened MultiIndex columns.")

    if df.empty:
        raise ValueError(
            f"Empty DataFrame returned for {ticker} ({start} → {end}). "
            "Check ticker symbol or date range."
        )

    # ------------------------------------------------------------------
    # Normalize column names to lowercase
    # ------------------------------------------------------------------
    df.columns = [c.strip().lower() for c in df.columns]

    # Ensure only the canonical columns remain
    expected_cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns after download: {missing}")

    df = df[expected_cols].copy()
    df["volume"] = df["volume"].astype(float)

    # ------------------------------------------------------------------
    # Date handling — move index to a column, ensure datetime dtype
    # ------------------------------------------------------------------
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").reset_index(drop=True)
    df = df.set_index("date")

    # ------------------------------------------------------------------
    # Basic validation
    # ------------------------------------------------------------------
    if df.isnull().all(axis=None):
        raise ValueError("All values are NaN — download appears corrupt.")

    logger.info(
        "Market data fetched: %d rows, date range %s → %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_MARKET_FILE
    df.to_csv(output_path)
    logger.info("Market data saved to %s", output_path)

    elapsed = time.time() - t0
    logger.info("fetch_market_data completed in %.2f s", elapsed)

    return df


def load_market_data() -> pd.DataFrame:
    """Load cached market data from disk, fetching if necessary.

    Looks for the cached CSV at ``RAW_DATA_DIR / RAW_MARKET_FILE``.
    If the file does not exist, triggers a fresh download via
    :func:`fetch_market_data`.

    Returns:
        A ``pd.DataFrame`` with a ``DatetimeIndex`` named ``date``
        and columns ``[open, high, low, close, volume]``.
    """
    cache_path: Path = RAW_DATA_DIR / RAW_MARKET_FILE

    if not cache_path.exists():
        logger.warning(
            "Cached market data not found at %s — downloading fresh.", cache_path
        )
        return fetch_market_data()

    logger.info("Loading cached market data from %s", cache_path)

    try:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        if "volume" in df.columns:
            df["volume"] = df["volume"].astype(float)
    except Exception as exc:
        logger.error("Failed to load cached market data: %s", exc)
        raise

    logger.info(
        "Loaded market data: %d rows, date range %s → %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )
    return df


def collect() -> None:
    """Orchestrator entry point — fetch and save market data."""
    logger.info("Starting market data collection via collect() …")
    fetch_market_data()
    logger.info("Market data collection via collect() complete.")

