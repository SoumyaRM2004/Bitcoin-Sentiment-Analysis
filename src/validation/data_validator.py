"""
Data Validation Orchestrator
=================================
Validates schemas and quality metrics for all ingested raw datasets.
"""
from pathlib import Path
import pandas as pd

from config.config import (
    RAW_DATA_DIR,
    RAW_MARKET_FILE,
    RAW_FEAR_GREED_FILE,
    RAW_NEWS_SENTIMENT_FILE,
    RAW_GOOGLE_TRENDS_FILE,
)
from src.utils.logger import get_logger
from src.validation.schema_validator import (
    validate_schema,
    MARKET_SCHEMA,
    FEAR_GREED_SCHEMA,
    SENTIMENT_SCHEMA,
    TRENDS_SCHEMA,
)
from src.validation.data_quality import validate_dataset

logger = get_logger(__name__)


def validate_all() -> None:
    """Validate all raw datasets against their schemas and quality rules.

    Raises:
        ValueError: If a schema check fails for the mandatory market data.
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA VALIDATION PIPELINE")
    logger.info("=" * 60)

    # 1. Market Data (Mandatory)
    market_path = RAW_DATA_DIR / RAW_MARKET_FILE
    if market_path.exists():
        df_market = pd.read_csv(market_path, parse_dates=["date"])
        if "volume" in df_market.columns:
            df_market["volume"] = df_market["volume"].astype(float)
        # Validate schema
        passed, errors = validate_schema(df_market, MARKET_SCHEMA, "Market Data")
        if not passed:
            raise ValueError(f"Market data schema validation failed: {errors}")
        # Validate data quality
        validate_dataset(df_market, "Market Data", date_col="date")
    else:
        raise FileNotFoundError(f"Mandatory market data file not found at {market_path}")

    # 2. Fear & Greed (Optional)
    fg_path = RAW_DATA_DIR / RAW_FEAR_GREED_FILE
    if fg_path.exists():
        df_fg = pd.read_csv(fg_path, parse_dates=["date"])
        validate_schema(df_fg, FEAR_GREED_SCHEMA, "Fear & Greed Index")
        validate_dataset(df_fg, "Fear & Greed Index", date_col="date")
    else:
        logger.warning("Fear & Greed index file not found at %s. Skipping.", fg_path)

    # 3. News Sentiment (Optional)
    sentiment_path = RAW_DATA_DIR / RAW_NEWS_SENTIMENT_FILE
    if sentiment_path.exists():
        df_sentiment = pd.read_csv(sentiment_path, parse_dates=["date"])
        validate_schema(df_sentiment, SENTIMENT_SCHEMA, "News Sentiment")
        validate_dataset(df_sentiment, "News Sentiment", date_col="date")
    else:
        logger.warning("News sentiment file not found at %s. Skipping.", sentiment_path)

    # 4. Google Trends (Optional)
    trends_path = RAW_DATA_DIR / RAW_GOOGLE_TRENDS_FILE
    if trends_path.exists():
        df_trends = pd.read_csv(trends_path, parse_dates=["date"])
        validate_schema(df_trends, TRENDS_SCHEMA, "Google Trends")
        validate_dataset(df_trends, "Google Trends", date_col="date")
    else:
        logger.warning("Google Trends file not found at %s. Skipping.", trends_path)

    logger.info("DATA VALIDATION PIPELINE COMPLETE")
    logger.info("=" * 60)
