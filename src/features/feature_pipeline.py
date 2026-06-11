"""
Feature Engineering Pipeline
=================================
Merges raw datasets, engineers market, sentiment, Fear & Greed, and search features,
and constructs the forward volatility target variable.
"""
from pathlib import Path
import pandas as pd

from config.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_MARKET_FILE,
    RAW_FEAR_GREED_FILE,
    RAW_NEWS_SENTIMENT_FILE,
    RAW_GOOGLE_TRENDS_FILE,
    MERGED_DATASET_FILE,
    FEATURES_DATASET_FILE,
    VOLATILITY_THRESHOLD,
    FORWARD_WINDOW,
)
from src.utils.logger import get_logger
from src.features.market_features import build_market_features
from src.features.sentiment_features import build_sentiment_features

logger = get_logger(__name__)


def run() -> None:
    """Run the feature engineering pipeline.

    Loads all raw datasets, performs sequential merging, engineers features
    across all domains, builds the target label, and persists files.
    """
    logger.info("=" * 60)
    logger.info("STARTING FEATURE ENGINEERING PIPELINE")
    logger.info("=" * 60)

    # 1. Load raw datasets
    market_path = RAW_DATA_DIR / RAW_MARKET_FILE
    fg_path = RAW_DATA_DIR / RAW_FEAR_GREED_FILE
    sentiment_path = RAW_DATA_DIR / RAW_NEWS_SENTIMENT_FILE
    trends_path = RAW_DATA_DIR / RAW_GOOGLE_TRENDS_FILE

    if not market_path.exists():
        raise FileNotFoundError(f"Mandatory market data not found at {market_path}")

    # Load market data (the base DataFrame)
    df_market = pd.read_csv(market_path, parse_dates=["date"])
    logger.info("Loaded market data: %s", df_market.shape)

    # Ensure date is sorted ascending
    df_market = df_market.sort_values("date").reset_index(drop=True)

    # Start merging
    merged_df = df_market.copy()

    # Load and merge Fear & Greed
    if fg_path.exists():
        df_fg = pd.read_csv(fg_path, parse_dates=["date"])
        # Select relevant columns
        df_fg = df_fg[["date", "fg_value", "fg_classification"]]
        merged_df = pd.merge(merged_df, df_fg, on="date", how="left")
        logger.info("Merged Fear & Greed: shape is now %s", merged_df.shape)
    else:
        logger.warning("Fear & Greed data not found. Skipping merge.")

    # Load and merge news sentiment
    if sentiment_path.exists():
        df_sentiment = pd.read_csv(sentiment_path, parse_dates=["date"])
        # Ensure we only have the required columns
        sentiment_cols = [
            "date", "avg_daily_sentiment", "positive_count",
            "negative_count", "neutral_count", "total_articles"
        ]
        available_cols = [c for c in sentiment_cols if c in df_sentiment.columns]
        merged_df = pd.merge(merged_df, df_sentiment[available_cols], on="date", how="left")
        logger.info("Merged News Sentiment: shape is now %s", merged_df.shape)
    else:
        logger.warning("News Sentiment data not found. Skipping merge.")

    # Load and merge Google Trends
    if trends_path.exists():
        df_trends = pd.read_csv(trends_path, parse_dates=["date"])
        trends_cols = ["date", "search_bitcoin", "search_btc"]
        available_cols = [c for c in trends_cols if c in df_trends.columns]
        merged_df = pd.merge(merged_df, df_trends[available_cols], on="date", how="left")
        logger.info("Merged Google Trends: shape is now %s", merged_df.shape)
    else:
        logger.warning("Google Trends data not found. Skipping merge.")

    # Save merged dataset
    merged_path = PROCESSED_DATA_DIR / MERGED_DATASET_FILE
    merged_df.to_csv(merged_path, index=False)
    logger.info("Saved merged dataset to %s", merged_path)

    # 2. Engineer features
    # Set date as index for feature engineering functions
    features_df = merged_df.set_index("date")

    # A. Market Features
    features_df = build_market_features(features_df)

    # B. Sentiment Features
    features_df = build_sentiment_features(features_df)

    # C. Fear & Greed Features
    if "fg_value" in features_df.columns:
        # Fill missing values if any
        features_df["fg_value"] = features_df["fg_value"].ffill().bfill()
        features_df["fg_avg_7d"] = (
            features_df["fg_value"]
            .rolling(window=7, min_periods=1)
            .mean()
        )
        features_df["fg_avg_14d"] = (
            features_df["fg_value"]
            .rolling(window=14, min_periods=1)
            .mean()
        )
        features_df["fg_delta"] = features_df["fg_value"].diff().fillna(0.0)
        logger.info("Engineered Fear & Greed features.")
    else:
        logger.warning("Fear & Greed columns missing. Fear & Greed features skipped.")

    # D. Search Features
    if "search_bitcoin" in features_df.columns:
        features_df["search_bitcoin"] = features_df["search_bitcoin"].ffill().bfill()
        if "search_btc" in features_df.columns:
            features_df["search_btc"] = features_df["search_btc"].ffill().bfill()

        # search_growth_pct: day-over-day pct change of search interest
        features_df["search_growth_pct"] = features_df["search_bitcoin"].pct_change().fillna(0.0)
        # search_momentum: 7-day rolling average of growth rate
        features_df["search_momentum"] = (
            features_df["search_growth_pct"]
            .rolling(window=7, min_periods=1)
            .mean()
        )
        logger.info("Engineered Google Trends search features.")
    else:
        logger.warning("Google Trends search columns missing. Search features skipped.")

    # E. Construct forward risk target label
    # Target: 1 if next-day absolute return exceeds VOLATILITY_THRESHOLD (5%), else 0
    if "daily_return" in features_df.columns:
        next_day_return = features_df["daily_return"].shift(-FORWARD_WINDOW)
        features_df["risk_label"] = (next_day_return.abs() >= VOLATILITY_THRESHOLD).astype(int)
        logger.info("Constructed target label 'risk_label' using shift=%d, threshold=%.2f", -FORWARD_WINDOW, VOLATILITY_THRESHOLD)
    else:
        raise ValueError("Cannot construct target variable: 'daily_return' column missing.")

    # Reset index to save with date column
    features_df = features_df.reset_index()

    # Save final features dataset
    features_path = PROCESSED_DATA_DIR / FEATURES_DATASET_FILE
    features_df.to_csv(features_path, index=False)
    logger.info("Saved features dataset to %s (%s)", features_path, features_df.shape)

    logger.info("FEATURE ENGINEERING PIPELINE COMPLETE")
    logger.info("=" * 60)
