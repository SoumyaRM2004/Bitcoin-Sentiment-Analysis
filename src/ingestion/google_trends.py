"""
Google Trends Ingestion — pytrends
=====================================
Fetches Google Trends "interest over time" data for Bitcoin-related
keywords via the unofficial ``pytrends`` library.  Implements retry
logic with exponential back-off and a synthetic fallback for when
the API is rate-limited.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from config.config import (
    GOOGLE_TRENDS_CATEGORY,
    GOOGLE_TRENDS_GEO,
    GOOGLE_TRENDS_KEYWORDS,
    RAW_DATA_DIR,
    RAW_GOOGLE_TRENDS_FILE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Maximum number of retries before falling back to synthetic data
_MAX_RETRIES: int = 3
_INITIAL_BACKOFF_S: float = 15.0


def fetch_google_trends(
    keywords: list[str] = GOOGLE_TRENDS_KEYWORDS,
    timeframe: str = "2020-01-01 2026-06-01",
) -> pd.DataFrame:
    """Fetch Google Trends interest-over-time data.

    The pytrends library is an *unofficial* wrapper around Google
    Trends — it is subject to rate limiting.  This function retries
    with exponential back-off and falls back to
    :func:`generate_synthetic_trends` if all attempts fail.

    Weekly data returned by the API is resampled to daily frequency
    using linear interpolation.

    Args:
        keywords: List of search terms (max 5 per request).
        timeframe: Date range string understood by pytrends, e.g.
            ``"2020-01-01 2024-01-01"``.

    Returns:
        A ``pd.DataFrame`` indexed by ``date`` with one column per
        keyword (lowercased, spaces replaced with underscores) plus
        a convenience column ``search_bitcoin``.
    """
    t0 = time.time()
    logger.info(
        "Fetching Google Trends: keywords=%s, timeframe='%s'",
        keywords,
        timeframe,
    )

    df: pd.DataFrame | None = None

    try:
        from pytrends.request import TrendReq  # noqa: WPS433
    except ImportError:
        logger.warning(
            "pytrends is not installed — generating synthetic trends."
        )
        return generate_synthetic_trends()

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            pytrends = TrendReq(hl="en-US", tz=360)
            pytrends.build_payload(
                keywords,
                cat=GOOGLE_TRENDS_CATEGORY,
                timeframe=timeframe,
                geo=GOOGLE_TRENDS_GEO,
            )
            df = pytrends.interest_over_time()

            if df is not None and not df.empty:
                logger.info(
                    "Google Trends API returned %d rows on attempt %d.",
                    len(df),
                    attempt,
                )
                break

            logger.warning(
                "Google Trends returned empty data on attempt %d.", attempt
            )

        except Exception as exc:
            wait = _INITIAL_BACKOFF_S * (2 ** (attempt - 1))
            logger.warning(
                "Google Trends attempt %d/%d failed (%s). "
                "Retrying in %.0f s …",
                attempt,
                _MAX_RETRIES,
                exc,
                wait,
            )
            time.sleep(wait)

    # ------------------------------------------------------------------
    # Fallback to synthetic data
    # ------------------------------------------------------------------
    if df is None or df.empty:
        logger.error(
            "All %d Google Trends attempts failed — using synthetic data.",
            _MAX_RETRIES,
        )
        return generate_synthetic_trends()

    # ------------------------------------------------------------------
    # Clean up columns
    # ------------------------------------------------------------------
    if "isPartial" in df.columns:
        df = df.drop(columns=["isPartial"])

    # Normalise column names: lowercase, replace spaces with underscores
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.index.name = "date"

    # ------------------------------------------------------------------
    # Resample weekly → daily using linear interpolation
    # ------------------------------------------------------------------
    df = df.resample("D").interpolate(method="linear")
    df = df.round(2)

    # Ensure a canonical 'search_bitcoin' column exists
    if "bitcoin" in df.columns and "search_bitcoin" not in df.columns:
        df = df.rename(columns={"bitcoin": "search_bitcoin"})
    if "btc" in df.columns and "search_btc" not in df.columns:
        df = df.rename(columns={"btc": "search_btc"})

    logger.info(
        "Google Trends processed: %d daily rows, date range %s → %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_GOOGLE_TRENDS_FILE
    df.to_csv(output_path)
    logger.info("Google Trends saved to %s", output_path)

    elapsed = time.time() - t0
    logger.info("fetch_google_trends completed in %.2f s", elapsed)

    return df


# ======================================================================
# Synthetic Fallback
# ======================================================================


def generate_synthetic_trends(
    market_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate synthetic search-trend data correlated with market data.

    Fallback used when the Google Trends API is rate-limited or the
    ``pytrends`` library is not installed.  Uses price volatility and
    volume as proxies for public search interest.

    Args:
        market_df: Optional market OHLCV DataFrame indexed by ``date``.
            If ``None``, attempts to load the cached market file.

    Returns:
        A ``pd.DataFrame`` indexed by ``date`` with columns
        ``search_bitcoin`` and ``search_btc``.
    """
    logger.warning(
        "Generating SYNTHETIC Google Trends data. "
        "This is proxy data — not real search volume."
    )

    # If no market data provided, try loading from cache
    if market_df is None:
        from src.ingestion.market_data import load_market_data  # noqa: WPS433

        try:
            market_df = load_market_data()
        except Exception as exc:
            logger.error(
                "Cannot generate synthetic trends without market data: %s", exc
            )
            raise

    rng = np.random.default_rng(seed=42)

    df = market_df[["close", "volume"]].copy()

    # ------------------------------------------------------------------
    # Simulate "search interest" from volume z-score + noise
    # ------------------------------------------------------------------
    vol_z = (df["volume"] - df["volume"].mean()) / (df["volume"].std() + 1e-9)
    base_interest = 50 + 15 * vol_z  # centre around 50

    noise = rng.normal(0, 5, size=len(df))
    df["search_bitcoin"] = (base_interest + noise).clip(0, 100).round(0).astype(int)

    # BTC search term — correlated but noisier
    noise2 = rng.normal(0, 8, size=len(df))
    df["search_btc"] = (
        (df["search_bitcoin"] * 0.6 + 20 + noise2).clip(0, 100).round(0).astype(int)
    )

    result = df[["search_bitcoin", "search_btc"]].copy()

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_GOOGLE_TRENDS_FILE
    result.to_csv(output_path)
    logger.info(
        "Synthetic trends saved to %s (%d rows)", output_path, len(result)
    )

    return result


def load_google_trends() -> pd.DataFrame | None:
    """Load cached Google Trends data from disk.

    Returns:
        A ``pd.DataFrame`` indexed by ``date``, or ``None`` if no cache
        exists.
    """
    cache_path: Path = RAW_DATA_DIR / RAW_GOOGLE_TRENDS_FILE

    if not cache_path.exists():
        logger.warning("No cached Google Trends data at %s", cache_path)
        return None

    logger.info("Loading cached Google Trends data from %s", cache_path)

    try:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
    except Exception as exc:
        logger.error("Failed to load cached Google Trends data: %s", exc)
        raise

    logger.info("Loaded Google Trends data: %d rows", len(df))
    return df


def collect() -> None:
    """Orchestrator entry point — fetch and save Google Trends data."""
    logger.info("Starting Google Trends collection via collect() …")
    fetch_google_trends()
    logger.info("Google Trends collection via collect() complete.")

