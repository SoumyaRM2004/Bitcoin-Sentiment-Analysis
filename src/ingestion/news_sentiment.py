"""
News Sentiment Ingestion — VADER / FinBERT Pipeline
======================================================
Scores news headlines using either the lightweight VADER sentiment
analyser or the transformer-based FinBERT model, aggregates scores
to daily granularity, and provides a synthetic fallback when no real
news dataset is available.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config.config import (
    RAW_DATA_DIR,
    RAW_NEWS_SENTIMENT_FILE,
    SENTIMENT_ENGINE,
    VADER_COMPOUND_NEGATIVE_THRESHOLD,
    VADER_COMPOUND_POSITIVE_THRESHOLD,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ======================================================================
# Sentiment Scoring Engines
# ======================================================================


def analyze_sentiment_vader(headlines: list[str]) -> list[dict]:
    """Score headlines using the VADER sentiment analyser.

    For each headline the function returns the four VADER scores
    (compound, pos, neg, neu) plus a categorical ``label``.

    Args:
        headlines: List of headline strings to analyse.

    Returns:
        A list of dicts, one per headline, each containing:
        ``compound``, ``pos``, ``neg``, ``neu``, and ``label``.
    """
    analyzer = SentimentIntensityAnalyzer()
    results: list[dict] = []

    for headline in headlines:
        scores = analyzer.polarity_scores(str(headline))
        compound = scores["compound"]

        if compound >= VADER_COMPOUND_POSITIVE_THRESHOLD:
            label = "positive"
        elif compound <= VADER_COMPOUND_NEGATIVE_THRESHOLD:
            label = "negative"
        else:
            label = "neutral"

        results.append(
            {
                "headline": headline,
                "compound": compound,
                "pos": scores["pos"],
                "neg": scores["neg"],
                "neu": scores["neu"],
                "label": label,
            }
        )

    logger.info(
        "VADER scored %d headlines — positive=%d, negative=%d, neutral=%d",
        len(results),
        sum(1 for r in results if r["label"] == "positive"),
        sum(1 for r in results if r["label"] == "negative"),
        sum(1 for r in results if r["label"] == "neutral"),
    )
    return results


def analyze_sentiment_finbert(headlines: list[str]) -> list[dict]:
    """Score headlines using the FinBERT transformer model.

    Falls back to VADER automatically if ``transformers`` or ``torch``
    are not installed.

    Args:
        headlines: List of headline strings to analyse.

    Returns:
        A list of dicts with keys ``headline``, ``compound``,
        ``pos``, ``neg``, ``neu``, and ``label``.
    """
    try:
        from transformers import pipeline as hf_pipeline  # noqa: WPS433
    except ImportError:
        logger.warning(
            "transformers / torch not installed — falling back to VADER."
        )
        return analyze_sentiment_vader(headlines)

    logger.info("Loading FinBERT pipeline (ProsusAI/finbert) …")
    try:
        classifier = hf_pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            truncation=True,
            max_length=512,
        )
    except Exception as exc:
        logger.error("FinBERT pipeline creation failed: %s — falling back to VADER.", exc)
        return analyze_sentiment_vader(headlines)

    results: list[dict] = []

    # Process in batches of 32 for memory efficiency
    batch_size = 32
    for i in range(0, len(headlines), batch_size):
        batch = [str(h) for h in headlines[i : i + batch_size]]
        try:
            preds = classifier(batch)
        except Exception as exc:
            logger.error("FinBERT inference failed on batch %d: %s", i, exc)
            # Fall back to VADER for this batch
            preds = None

        if preds is None:
            batch_results = analyze_sentiment_vader(batch)
            results.extend(batch_results)
            continue

        for headline, pred in zip(batch, preds):
            raw_label = pred["label"].lower()
            score = pred["score"]

            # Map FinBERT labels to compound-style score
            if raw_label == "positive":
                compound = score
                pos, neg, neu = score, 0.0, 1.0 - score
            elif raw_label == "negative":
                compound = -score
                pos, neg, neu = 0.0, score, 1.0 - score
            else:  # neutral
                compound = 0.0
                pos, neg, neu = 0.0, 0.0, score

            results.append(
                {
                    "headline": headline,
                    "compound": round(compound, 4),
                    "pos": round(pos, 4),
                    "neg": round(neg, 4),
                    "neu": round(neu, 4),
                    "label": raw_label,
                }
            )

    logger.info(
        "FinBERT scored %d headlines — positive=%d, negative=%d, neutral=%d",
        len(results),
        sum(1 for r in results if r["label"] == "positive"),
        sum(1 for r in results if r["label"] == "negative"),
        sum(1 for r in results if r["label"] == "neutral"),
    )
    return results


# ======================================================================
# Daily Aggregation
# ======================================================================


def process_news_data(
    news_df: pd.DataFrame,
    text_column: str = "headline",
    date_column: str = "date",
) -> pd.DataFrame:
    """Score each headline and aggregate to daily granularity.

    Dispatches to the sentiment engine configured in
    ``config.SENTIMENT_ENGINE`` (``"vader"`` or ``"finbert"``).

    Args:
        news_df: DataFrame containing at least ``text_column`` and
            ``date_column``.
        text_column: Column name containing headline text.
        date_column: Column name containing publication date.

    Returns:
        A ``pd.DataFrame`` indexed by ``date`` with columns:
        ``avg_daily_sentiment``, ``positive_count``,
        ``negative_count``, ``neutral_count``, ``total_articles``.
    """
    t0 = time.time()
    logger.info("Processing %d headlines with engine='%s' …", len(news_df), SENTIMENT_ENGINE)

    headlines = news_df[text_column].tolist()

    if SENTIMENT_ENGINE == "finbert":
        scored = analyze_sentiment_finbert(headlines)
    else:
        scored = analyze_sentiment_vader(headlines)

    scored_df = pd.DataFrame(scored)
    scored_df["date"] = pd.to_datetime(news_df[date_column].values)

    # ------------------------------------------------------------------
    # Daily aggregation
    # ------------------------------------------------------------------
    daily = scored_df.groupby("date").agg(
        avg_daily_sentiment=("compound", "mean"),
        positive_count=("label", lambda s: (s == "positive").sum()),
        negative_count=("label", lambda s: (s == "negative").sum()),
        neutral_count=("label", lambda s: (s == "neutral").sum()),
        total_articles=("compound", "size"),
    )

    daily = daily.sort_index()

    logger.info(
        "Daily sentiment aggregated: %d days, range %s → %s",
        len(daily),
        daily.index.min().date(),
        daily.index.max().date(),
    )

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_NEWS_SENTIMENT_FILE
    daily.to_csv(output_path)
    logger.info("Sentiment data saved to %s", output_path)

    elapsed = time.time() - t0
    logger.info("process_news_data completed in %.2f s", elapsed)

    return daily


# ======================================================================
# Synthetic Fallback
# ======================================================================


def generate_synthetic_news_sentiment(market_df: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic sentiment data derived from market movements.

    This is a **fallback** used when no real news dataset is available.
    Daily returns and volume are used as proxies for market sentiment.
    A small amount of noise is added for realism.

    **IMPORTANT**: The resulting data is synthetic / proxy data and must
    be clearly documented as such in any downstream analysis.

    Args:
        market_df: Market OHLCV DataFrame indexed by ``date`` with at
            least ``close`` and ``volume`` columns.

    Returns:
        A ``pd.DataFrame`` indexed by ``date`` with columns:
        ``avg_daily_sentiment``, ``positive_count``,
        ``negative_count``, ``neutral_count``, ``total_articles``,
        ``positive_news_ratio``, ``negative_news_ratio``,
        ``neutral_news_ratio``.
    """
    logger.warning(
        "Generating SYNTHETIC news sentiment from market data. "
        "This is proxy data — not real headlines."
    )

    rng = np.random.default_rng(seed=42)

    df = market_df[["close", "volume"]].copy()
    df["daily_return"] = df["close"].pct_change().fillna(0.0)

    # ------------------------------------------------------------------
    # Map returns to a compound-like sentiment in [-1, 1]
    # ------------------------------------------------------------------
    raw_sentiment = df["daily_return"].clip(-0.15, 0.15) / 0.15  # normalise
    noise = rng.normal(0, 0.15, size=len(df))
    df["avg_daily_sentiment"] = (raw_sentiment + noise).clip(-1, 1).round(4)

    # ------------------------------------------------------------------
    # Generate plausible article counts (5–25 per day)
    # ------------------------------------------------------------------
    df["total_articles"] = rng.integers(5, 26, size=len(df))

    # Split into positive / negative / neutral proportionally
    pos_frac = (df["avg_daily_sentiment"].clip(0, 1) * 0.5 + 0.2).round(2)
    neg_frac = ((-df["avg_daily_sentiment"]).clip(0, 1) * 0.5 + 0.1).round(2)
    neu_frac = (1.0 - pos_frac - neg_frac).clip(0, 1)

    df["positive_count"] = (df["total_articles"] * pos_frac).astype(int)
    df["negative_count"] = (df["total_articles"] * neg_frac).astype(int)
    df["neutral_count"] = (
        df["total_articles"] - df["positive_count"] - df["negative_count"]
    ).clip(0)

    # Ratios
    df["positive_news_ratio"] = (df["positive_count"] / df["total_articles"]).round(4)
    df["negative_news_ratio"] = (df["negative_count"] / df["total_articles"]).round(4)
    df["neutral_news_ratio"] = (df["neutral_count"] / df["total_articles"]).round(4)

    # ------------------------------------------------------------------
    # Drop helper columns and NaN from pct_change
    # ------------------------------------------------------------------
    result = df.drop(columns=["close", "volume", "daily_return"]).dropna()

    # ------------------------------------------------------------------
    # Cache to disk
    # ------------------------------------------------------------------
    output_path: Path = RAW_DATA_DIR / RAW_NEWS_SENTIMENT_FILE
    result.to_csv(output_path)
    logger.info(
        "Synthetic sentiment saved to %s (%d rows)", output_path, len(result)
    )

    return result


def load_news_sentiment() -> pd.DataFrame | None:
    """Load cached news sentiment from disk if available.

    Returns:
        A ``pd.DataFrame`` indexed by ``date``, or ``None`` if no cache
        exists.  The caller is responsible for invoking
        :func:`generate_synthetic_news_sentiment` as a fallback.
    """
    cache_path: Path = RAW_DATA_DIR / RAW_NEWS_SENTIMENT_FILE

    if not cache_path.exists():
        logger.warning("No cached sentiment data at %s", cache_path)
        return None

    logger.info("Loading cached sentiment data from %s", cache_path)

    try:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
    except Exception as exc:
        logger.error("Failed to load cached sentiment data: %s", exc)
        raise

    logger.info("Loaded sentiment data: %d rows", len(df))
    return df


def collect() -> None:
    """Orchestrator entry point — load cached sentiment or generate synthetic fallback."""
    logger.info("Starting news sentiment collection via collect() …")
    cached = load_news_sentiment()
    if cached is not None:
        logger.info("News sentiment loaded from cache.")
    else:
        logger.warning("No cached news sentiment found. Generating synthetic fallback.")
        from src.ingestion.market_data import load_market_data
        market_df = load_market_data()
        generate_synthetic_news_sentiment(market_df)
    logger.info("News sentiment collection via collect() complete.")

