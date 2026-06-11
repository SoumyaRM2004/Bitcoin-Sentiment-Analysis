"""
Fear & Greed Index Ingestion — Alternative.me API
====================================================
Fetches the historical Crypto Fear & Greed Index from the
Alternative.me public API and caches the result to disk.
"""

import time
from pathlib import Path

import pandas as pd
import requests

from config.config import (
    FEAR_GREED_API_URL,
    FEAR_GREED_DATE_FORMAT,
    FEAR_GREED_LIMIT,
    RAW_DATA_DIR,
    RAW_FEAR_GREED_FILE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def fetch_fear_greed_index(limit: int = FEAR_GREED_LIMIT) -> pd.DataFrame:
    """Fetch historical Fear & Greed Index from Alternative.me.

    Makes a GET request to the public API, parses the JSON response,
    and returns a clean DataFrame sorted by ascending date.

    API endpoint:
        ``GET https://api.alternative.me/fng/?limit=0&format=json&date_format=us``

    Args:
        limit: Number of data-points to request.  ``0`` retrieves all
            available history.

    Returns:
        A ``pd.DataFrame`` with columns
        ``[date, fg_value, fg_classification]`` indexed by ``date``.

    Raises:
        requests.HTTPError: If the API returns a non-200 status code.
        ValueError: If the response contains no data.
    """
    t0 = time.time()
    logger.info("Fetching Fear & Greed Index (limit=%s) …", limit)

    params = {
        "limit": limit,
        "format": "json",
        "date_format": FEAR_GREED_DATE_FORMAT,
    }

    try:
        response = requests.get(FEAR_GREED_API_URL, params=params, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Fear & Greed API request failed: %s", exc)
        raise

    payload = response.json()
    data = payload.get("data")

    if not data:
        raise ValueError(
            "Fear & Greed API returned an empty data array. "
            f"Full response: {payload}"
        )

    logger.info("API returned %d records.", len(data))

    # ------------------------------------------------------------------
    # Build DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame(data)

    # Rename columns to canonical names
    rename_map = {
        "timestamp": "date",
        "value": "fg_value",
        "value_classification": "fg_classification",
    }
    df = df.rename(columns=rename_map)

    # Keep only the columns we need
    keep_cols = ["date", "fg_value", "fg_classification"]
    available = [c for c in keep_cols if c in df.columns]
    df = df[available].copy()

    # ------------------------------------------------------------------
    # Type conversions
    # ------------------------------------------------------------------
    df["fg_value"] = pd.to_numeric(df["fg_value"], errors="coerce").astype(int)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df["date"] = df["date"].dt.tz_localize(None)

    # Sort ascending by date
    df = df.sort_values("date").reset_index(drop=True)
    df = df.set_index("date")

    # ------------------------------------------------------------------
    # Basic validation
    # ------------------------------------------------------------------
    if df.empty:
        raise ValueError("Fear & Greed DataFrame is empty after processing.")

    logger.info(
        "Fear & Greed data processed: %d rows, date range %s → %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_FEAR_GREED_FILE
    df.to_csv(output_path)
    logger.info("Fear & Greed data saved to %s", output_path)

    elapsed = time.time() - t0
    logger.info("fetch_fear_greed_index completed in %.2f s", elapsed)

    return df


def load_fear_greed_data() -> pd.DataFrame:
    """Load cached Fear & Greed data from disk, fetching if necessary.

    Returns:
        A ``pd.DataFrame`` indexed by ``date`` with columns
        ``[fg_value, fg_classification]``.
    """
    cache_path: Path = RAW_DATA_DIR / RAW_FEAR_GREED_FILE

    if not cache_path.exists():
        logger.warning(
            "Cached Fear & Greed data not found at %s — downloading fresh.",
            cache_path,
        )
        return fetch_fear_greed_index()

    logger.info("Loading cached Fear & Greed data from %s", cache_path)

    try:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
    except Exception as exc:
        logger.error("Failed to load cached Fear & Greed data: %s", exc)
        raise

    logger.info(
        "Loaded Fear & Greed data: %d rows, date range %s → %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )
    return df


def collect() -> None:
    """Orchestrator entry point — fetch and save Fear & Greed data."""
    logger.info("Starting Fear & Greed collection via collect() …")
    fetch_fear_greed_index()
    logger.info("Fear & Greed collection via collect() complete.")

