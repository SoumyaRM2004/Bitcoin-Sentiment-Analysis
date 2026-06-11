"""
Bitcoin Risk Analytics — Centralized Configuration
====================================================
Single source of truth for all project-wide settings,
paths, parameters, thresholds, and constants.

Architecture Decision:
    Configuration is defined as module-level constants rather than
    a YAML/JSON file to enable IDE autocompletion, type checking,
    and import-time validation. For environment-specific overrides,
    use environment variables (see FLASK_SECRET_KEY example).
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple


# ============================================================================
# PATH CONFIGURATION
# ============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODEL_DIR: Path = DATA_DIR / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
LOG_DIR: Path = PROJECT_ROOT / "logs"

# Auto-create required directories at import time
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, REPORTS_DIR, DATABASE_DIR, LOG_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ============================================================================
# DATA COLLECTION — MARKET DATA
# ============================================================================

BTC_TICKER: str = "BTC-USD"
DATA_START_DATE: str = "2020-01-01"
DATA_END_DATE: str | None = None  # None = use current date


# ============================================================================
# DATA COLLECTION — FEAR & GREED INDEX
# ============================================================================

FEAR_GREED_API_URL: str = "https://api.alternative.me/fng/"
FEAR_GREED_LIMIT: int = 0  # 0 = fetch all available history
FEAR_GREED_DATE_FORMAT: str = "us"


# ============================================================================
# DATA COLLECTION — GOOGLE TRENDS
# ============================================================================

GOOGLE_TRENDS_KEYWORDS: List[str] = [
    "Bitcoin",
    "BTC",
    "Crypto Crash",
    "Cryptocurrency",
]
GOOGLE_TRENDS_GEO: str = ""  # Empty = worldwide
GOOGLE_TRENDS_CATEGORY: int = 0  # 0 = all categories


# ============================================================================
# DATA COLLECTION — NEWS SENTIMENT
# ============================================================================

# Engine choice: "vader" (lightweight, ~5MB) or "finbert" (accurate, ~2.5GB)
SENTIMENT_ENGINE: str = "vader"
FINBERT_MODEL_NAME: str = "ProsusAI/finbert"
VADER_COMPOUND_POSITIVE_THRESHOLD: float = 0.05
VADER_COMPOUND_NEGATIVE_THRESHOLD: float = -0.05


# ============================================================================
# FEATURE ENGINEERING — TECHNICAL INDICATORS
# ============================================================================

ROLLING_WINDOWS: List[int] = [7, 14, 30]

# RSI (Relative Strength Index)
RSI_PERIOD: int = 14

# MACD (Moving Average Convergence Divergence)
MACD_FAST_PERIOD: int = 12
MACD_SLOW_PERIOD: int = 26
MACD_SIGNAL_PERIOD: int = 9

# Bollinger Bands
BOLLINGER_WINDOW: int = 20
BOLLINGER_NUM_STD: int = 2


# ============================================================================
# TARGET VARIABLE — RISK LABEL
# ============================================================================

# Volatility threshold for binary risk classification
# If next-day absolute return exceeds this, label = 1 (High Risk)
VOLATILITY_THRESHOLD: float = 0.05  # 5%
FORWARD_WINDOW: int = 1  # Predict risk N trading days ahead


# ============================================================================
# RISK SCORE ENGINE
# ============================================================================

RISK_SCORE_MIN: int = 0
RISK_SCORE_MAX: int = 100

RISK_BANDS: Dict[str, Tuple[int, int]] = {
    "Low Risk": (0, 25),
    "Moderate Risk": (25, 50),
    "High Risk": (50, 75),
    "Extreme Risk": (75, 100),
}

RISK_BAND_COLORS: Dict[str, str] = {
    "Low Risk": "#00ff88",
    "Moderate Risk": "#ffd700",
    "High Risk": "#ff8c00",
    "Extreme Risk": "#ff4444",
}


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42
CV_FOLDS: int = 5

MODEL_PARAMS: Dict[str, dict] = {
    "logistic_regression": {
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
        "solver": "lbfgs",
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
    },
}


# ============================================================================
# FEATURE DEFINITIONS — Canonical Feature Names
# ============================================================================

MARKET_FEATURES: List[str] = [
    "daily_return",
    "return_7d",
    "return_14d",
    "ma_7d",
    "ma_14d",
    "ma_30d",
    "volatility_7d",
    "volatility_14d",
    "volume_change_pct",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bollinger_upper",
    "bollinger_lower",
    "bollinger_width",
]

SENTIMENT_FEATURES: List[str] = [
    "avg_daily_sentiment",
    "positive_news_ratio",
    "negative_news_ratio",
    "neutral_news_ratio",
    "sentiment_momentum",
    "sentiment_avg_7d",
    "sentiment_avg_14d",
]

FEAR_GREED_FEATURES: List[str] = [
    "fg_value",
    "fg_avg_7d",
    "fg_avg_14d",
    "fg_delta",
]

SEARCH_FEATURES: List[str] = [
    "search_bitcoin",
    "search_btc",
    "search_growth_pct",
    "search_momentum",
]

ALL_FEATURES: List[str] = (
    MARKET_FEATURES
    + SENTIMENT_FEATURES
    + FEAR_GREED_FEATURES
    + SEARCH_FEATURES
)

TARGET_COLUMN: str = "risk_label"


# ============================================================================
# DATA FILE NAMES — Canonical Output Paths
# ============================================================================

RAW_MARKET_FILE: str = "btc_market_data.csv"
RAW_FEAR_GREED_FILE: str = "fear_greed_index.csv"
RAW_NEWS_SENTIMENT_FILE: str = "news_sentiment.csv"
RAW_GOOGLE_TRENDS_FILE: str = "google_trends.csv"

MERGED_DATASET_FILE: str = "merged_dataset.csv"
FEATURES_DATASET_FILE: str = "features_dataset.csv"

EVALUATION_REPORT_FILE: str = "evaluation_report.json"
SHAP_RESULTS_FILE: str = "shap_results.json"
FEATURE_IMPORTANCE_FILE: str = "feature_importance.json"


# ============================================================================
# FLASK APPLICATION
# ============================================================================

FLASK_HOST: str = "0.0.0.0"
FLASK_PORT: int = 5000
FLASK_DEBUG: bool = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
SECRET_KEY: str = os.environ.get(
    "FLASK_SECRET_KEY",
    "btc-risk-analytics-dev-key-change-in-production",
)


# ============================================================================
# LOGGING
# ============================================================================

LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
LOG_FILE: str = "pipeline.log"
