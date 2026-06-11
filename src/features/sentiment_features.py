"""
Sentiment Feature Engineering
================================
Computes rolling averages, momentum, and news-label ratios from the
daily-aggregated sentiment DataFrame.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment rolling averages, momentum, and ratios.

    The function expects columns produced by the sentiment ingestion
    stage: ``avg_daily_sentiment``, ``positive_count``,
    ``negative_count``, ``neutral_count``, ``total_articles``.

    New features created:

    - ``sentiment_momentum`` — day-over-day change in
      ``avg_daily_sentiment``.
    - ``sentiment_avg_7d`` — 7-day rolling mean of
      ``avg_daily_sentiment``.
    - ``sentiment_avg_14d`` — 14-day rolling mean of
      ``avg_daily_sentiment``.
    - ``positive_news_ratio`` — fraction of positive articles.
    - ``negative_news_ratio`` — fraction of negative articles.
    - ``neutral_news_ratio`` — fraction of neutral articles.

    Args:
        df: Daily sentiment DataFrame.  Must contain at least the
            ``avg_daily_sentiment`` column; count columns are used
            for ratios if present.

    Returns:
        The input DataFrame augmented with the six new feature columns.
    """
    logger.info("Building sentiment features (input shape: %s) …", df.shape)

    df = df.copy()

    # ------------------------------------------------------------------
    # Rolling averages
    # ------------------------------------------------------------------
    if "avg_daily_sentiment" in df.columns:
        df["sentiment_momentum"] = df["avg_daily_sentiment"].diff()
        df["sentiment_avg_7d"] = (
            df["avg_daily_sentiment"]
            .rolling(window=7, min_periods=1)
            .mean()
        )
        df["sentiment_avg_14d"] = (
            df["avg_daily_sentiment"]
            .rolling(window=14, min_periods=1)
            .mean()
        )
    else:
        logger.warning(
            "'avg_daily_sentiment' column not found — "
            "skipping momentum and rolling averages."
        )

    # ------------------------------------------------------------------
    # News-label ratios
    # ------------------------------------------------------------------
    if "total_articles" in df.columns:
        total = df["total_articles"].replace(0, 1)  # avoid division by zero

        if "positive_count" in df.columns and "positive_news_ratio" not in df.columns:
            df["positive_news_ratio"] = (df["positive_count"] / total).round(4)

        if "negative_count" in df.columns and "negative_news_ratio" not in df.columns:
            df["negative_news_ratio"] = (df["negative_count"] / total).round(4)

        if "neutral_count" in df.columns and "neutral_news_ratio" not in df.columns:
            df["neutral_news_ratio"] = (df["neutral_count"] / total).round(4)
    else:
        logger.warning(
            "'total_articles' column not found — "
            "skipping news-label ratio features."
        )

    logger.info("Sentiment features built (output shape: %s).", df.shape)
    return df
