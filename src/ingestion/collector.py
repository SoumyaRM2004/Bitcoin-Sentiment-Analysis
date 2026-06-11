"""
Data Collection Orchestrator
================================
Runs all data-source collectors and returns a consolidated dictionary
of DataFrames.  Each collector is executed independently so that a
single failure does not block the remaining sources.
"""

import time

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def collect_all_data() -> dict[str, pd.DataFrame]:
    """Run all data collectors and return a dict of DataFrames.

    Each collector is wrapped in its own try/except so that a failure
    in one source (e.g. Google Trends rate-limit) does not prevent the
    other sources from being collected.

    Returns:
        A dictionary with up to four keys:

        - ``"market"`` — OHLCV data from Yahoo Finance.
        - ``"fear_greed"`` — Fear & Greed Index from Alternative.me.
        - ``"sentiment"`` — Daily news sentiment (real or synthetic).
        - ``"trends"`` — Google Trends search interest (real or synthetic).

        Any source that fails is omitted from the dict and logged as
        an error.

    Raises:
        RuntimeError: If the **market** dataset cannot be collected
            (it is the mandatory backbone for all downstream merges).
    """
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("DATA COLLECTION ORCHESTRATOR — START")
    logger.info("=" * 60)

    datasets: dict[str, pd.DataFrame] = {}

    # ==================================================================
    # 1. Market Data (mandatory — pipeline cannot proceed without it)
    # ==================================================================
    logger.info("[1/4] Collecting market data …")
    try:
        from src.ingestion.market_data import fetch_market_data  # noqa: WPS433

        datasets["market"] = fetch_market_data()
        logger.info(
            "  ✓ Market data collected: %d rows", len(datasets["market"])
        )
    except Exception as exc:
        logger.error("  ✗ Market data collection FAILED: %s", exc)
        raise RuntimeError(
            "Market data is required but could not be collected."
        ) from exc

    # ==================================================================
    # 2. Fear & Greed Index
    # ==================================================================
    logger.info("[2/4] Collecting Fear & Greed Index …")
    try:
        from src.ingestion.fear_greed import fetch_fear_greed_index  # noqa: WPS433

        datasets["fear_greed"] = fetch_fear_greed_index()
        logger.info(
            "  ✓ Fear & Greed data collected: %d rows",
            len(datasets["fear_greed"]),
        )
    except Exception as exc:
        logger.error(
            "  ✗ Fear & Greed collection failed (non-fatal): %s", exc
        )

    # ==================================================================
    # 3. News Sentiment (synthetic fallback if no real data)
    # ==================================================================
    logger.info("[3/4] Collecting news sentiment …")
    try:
        from src.ingestion.news_sentiment import (  # noqa: WPS433
            generate_synthetic_news_sentiment,
            load_news_sentiment,
        )

        cached = load_news_sentiment()
        if cached is not None:
            datasets["sentiment"] = cached
        else:
            datasets["sentiment"] = generate_synthetic_news_sentiment(
                datasets["market"]
            )
        logger.info(
            "  ✓ Sentiment data collected: %d rows",
            len(datasets["sentiment"]),
        )
    except Exception as exc:
        logger.error(
            "  ✗ Sentiment collection failed (non-fatal): %s", exc
        )

    # ==================================================================
    # 4. Google Trends
    # ==================================================================
    logger.info("[4/4] Collecting Google Trends …")
    try:
        from src.ingestion.google_trends import (  # noqa: WPS433
            fetch_google_trends,
        )

        datasets["trends"] = fetch_google_trends()
        logger.info(
            "  ✓ Google Trends data collected: %d rows",
            len(datasets["trends"]),
        )
    except Exception as exc:
        logger.error(
            "  ✗ Google Trends collection failed (non-fatal): %s", exc
        )

    # ==================================================================
    # Summary
    # ==================================================================
    elapsed = time.time() - t0
    collected = list(datasets.keys())
    logger.info("-" * 60)
    logger.info(
        "Collection complete in %.2f s — datasets collected: %s",
        elapsed,
        collected,
    )
    logger.info("=" * 60)

    return datasets
