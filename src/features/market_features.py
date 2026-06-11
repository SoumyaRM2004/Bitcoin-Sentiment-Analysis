"""
Market Feature Engineering — Technical Indicators
=====================================================
Computes a comprehensive set of technical indicators from raw OHLCV
data: returns, moving averages, volatility, RSI, MACD, Bollinger
Bands, and volume features.
"""

import pandas as pd

from config.config import (
    BOLLINGER_NUM_STD,
    BOLLINGER_WINDOW,
    MACD_FAST_PERIOD,
    MACD_SIGNAL_PERIOD,
    MACD_SLOW_PERIOD,
    ROLLING_WINDOWS,
    RSI_PERIOD,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily, 7-day, and 14-day percentage returns.

    Args:
        df: DataFrame with a ``close`` column.

    Returns:
        The input DataFrame augmented with ``daily_return``,
        ``return_7d``, and ``return_14d`` columns.
    """
    df = df.copy()
    df["daily_return"] = df["close"].pct_change()
    df["return_7d"] = df["close"].pct_change(periods=7)
    df["return_14d"] = df["close"].pct_change(periods=14)
    logger.info("Computed daily / 7d / 14d returns.")
    return df


def compute_moving_averages(
    df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Compute simple moving averages of the close price.

    Args:
        df: DataFrame with a ``close`` column.
        windows: List of look-back windows in days.
            Defaults to :data:`config.ROLLING_WINDOWS`.

    Returns:
        The input DataFrame augmented with ``ma_{w}d`` columns.
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    df = df.copy()
    for w in windows:
        col_name = f"ma_{w}d"
        df[col_name] = df["close"].rolling(window=w, min_periods=1).mean()

    logger.info("Computed moving averages for windows=%s.", windows)
    return df


def compute_volatility(
    df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Compute rolling volatility (standard deviation of daily returns).

    Args:
        df: DataFrame with a ``daily_return`` column.
        windows: List of look-back windows.
            Defaults to ``[7, 14]``.

    Returns:
        The input DataFrame augmented with ``volatility_{w}d`` columns.
    """
    if windows is None:
        windows = [7, 14]

    df = df.copy()

    if "daily_return" not in df.columns:
        df["daily_return"] = df["close"].pct_change()

    for w in windows:
        col_name = f"volatility_{w}d"
        df[col_name] = (
            df["daily_return"].rolling(window=w, min_periods=1).std()
        )

    logger.info("Computed rolling volatility for windows=%s.", windows)
    return df


def compute_rsi(
    df: pd.DataFrame,
    period: int = RSI_PERIOD,
) -> pd.DataFrame:
    """Compute the Relative Strength Index (RSI).

    Uses the standard RSI formula::

        RS  = avg_gain / avg_loss   (exponential moving average)
        RSI = 100 - (100 / (1 + RS))

    Args:
        df: DataFrame with a ``close`` column.
        period: Look-back period in days.

    Returns:
        The input DataFrame augmented with an ``rsi_{period}`` column.
    """
    df = df.copy()
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / (avg_loss + 1e-10)  # avoid division by zero
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))

    logger.info("Computed RSI (period=%d).", period)
    return df


def compute_macd(
    df: pd.DataFrame,
    fast: int = MACD_FAST_PERIOD,
    slow: int = MACD_SLOW_PERIOD,
    signal: int = MACD_SIGNAL_PERIOD,
) -> pd.DataFrame:
    """Compute MACD line, signal line, and histogram.

    Args:
        df: DataFrame with a ``close`` column.
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal EMA period.

    Returns:
        The input DataFrame augmented with ``macd``, ``macd_signal``,
        and ``macd_histogram`` columns.
    """
    df = df.copy()

    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()

    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_histogram"] = df["macd"] - df["macd_signal"]

    logger.info(
        "Computed MACD (fast=%d, slow=%d, signal=%d).", fast, slow, signal
    )
    return df


def compute_bollinger_bands(
    df: pd.DataFrame,
    window: int = BOLLINGER_WINDOW,
    num_std: int = BOLLINGER_NUM_STD,
) -> pd.DataFrame:
    """Compute Bollinger Bands (upper, lower, width).

    Args:
        df: DataFrame with a ``close`` column.
        window: Rolling window size.
        num_std: Number of standard deviations for the bands.

    Returns:
        The input DataFrame augmented with ``bollinger_upper``,
        ``bollinger_lower``, and ``bollinger_width`` columns.
    """
    df = df.copy()

    sma = df["close"].rolling(window=window, min_periods=1).mean()
    std = df["close"].rolling(window=window, min_periods=1).std()

    df["bollinger_upper"] = sma + num_std * std
    df["bollinger_lower"] = sma - num_std * std
    df["bollinger_width"] = df["bollinger_upper"] - df["bollinger_lower"]

    logger.info(
        "Computed Bollinger Bands (window=%d, num_std=%d).", window, num_std
    )
    return df


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volume change percentage.

    Args:
        df: DataFrame with a ``volume`` column.

    Returns:
        The input DataFrame augmented with a ``volume_change_pct``
        column.
    """
    df = df.copy()
    df["volume_change_pct"] = df["volume"].pct_change()
    logger.info("Computed volume change percentage.")
    return df


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all market feature transformations.

    Orchestrates the full suite of technical indicators in a
    deterministic order.

    Args:
        df: Raw OHLCV DataFrame with columns
            ``[open, high, low, close, volume]``.

    Returns:
        An enriched DataFrame with all original columns plus the
        computed feature columns.
    """
    logger.info("Building market features (input shape: %s) …", df.shape)

    df = compute_returns(df)
    df = compute_moving_averages(df)
    df = compute_volatility(df)
    df = compute_rsi(df)
    df = compute_macd(df)
    df = compute_bollinger_bands(df)
    df = compute_volume_features(df)

    logger.info("Market features built (output shape: %s).", df.shape)
    return df
