# Data Dictionary

> Bitcoin Risk Analytics — Complete Field Reference

This document defines every field across all datasets, engineered features, and model outputs used in the system.

---

## Raw Datasets

### 1. Bitcoin Market Data (`data/raw/btc_market_data.csv`)

| Field | Type | Unit | Description | Source |
|-------|------|------|-------------|--------|
| `date` | datetime | UTC | Trading date | Yahoo Finance |
| `open` | float64 | USD | Opening price of the day | Yahoo Finance |
| `high` | float64 | USD | Highest price during the day | Yahoo Finance |
| `low` | float64 | USD | Lowest price during the day | Yahoo Finance |
| `close` | float64 | USD | Closing price of the day | Yahoo Finance |
| `volume` | float64 | BTC | Trading volume in base currency | Yahoo Finance |

**Granularity:** Daily  
**Date Range:** 2020-01-01 to present  
**Missing Value Strategy:** Forward-fill (market closed days excluded by source)

---

### 2. Fear & Greed Index (`data/raw/fear_greed_index.csv`)

| Field | Type | Range | Description | Source |
|-------|------|-------|-------------|--------|
| `date` | datetime | — | Index publication date | Alternative.me |
| `fg_value` | int | 0–100 | Fear & Greed composite score | Alternative.me |
| `fg_classification` | string | — | Human-readable classification | Alternative.me |

**Classification Scale:**

| Range | Classification |
|-------|---------------|
| 0–24 | Extreme Fear |
| 25–49 | Fear |
| 50 | Neutral |
| 51–74 | Greed |
| 75–100 | Extreme Greed |

**Granularity:** Daily  
**Missing Value Strategy:** Forward-fill

---

### 3. News Sentiment (`data/raw/news_sentiment.csv`)

| Field | Type | Range | Description | Source |
|-------|------|-------|-------------|--------|
| `date` | datetime | — | Publication date | Aggregated |
| `avg_daily_sentiment` | float64 | -1 to 1 | Mean sentiment score for the day | VADER/FinBERT |
| `positive_count` | int | ≥0 | Number of positive headlines | Computed |
| `negative_count` | int | ≥0 | Number of negative headlines | Computed |
| `neutral_count` | int | ≥0 | Number of neutral headlines | Computed |
| `total_articles` | int | ≥0 | Total articles processed | Computed |

**Sentiment Scoring (VADER):**
- Compound score > 0.05 → Positive
- Compound score < -0.05 → Negative
- Otherwise → Neutral

**Granularity:** Daily (aggregated from article-level)  
**Missing Value Strategy:** Fill with 0 (neutral sentiment)

---

### 4. Google Trends (`data/raw/google_trends.csv`)

| Field | Type | Range | Description | Source |
|-------|------|-------|-------------|--------|
| `date` | datetime | — | Week start date (resampled to daily) | Google Trends |
| `search_bitcoin` | int | 0–100 | Relative search interest for "Bitcoin" | Google Trends |
| `search_btc` | int | 0–100 | Relative search interest for "BTC" | Google Trends |
| `search_crypto_crash` | int | 0–100 | Relative search interest for "Crypto Crash" | Google Trends |
| `search_cryptocurrency` | int | 0–100 | Relative search interest for "Cryptocurrency" | Google Trends |

**Note:** Values are relative (100 = peak popularity in the queried timeframe), NOT absolute search volume.

**Granularity:** Weekly (interpolated to daily)  
**Missing Value Strategy:** Linear interpolation

---

## Engineered Features

### Market Features (`src/features/market_features.py`)

| Feature | Type | Formula | Window |
|---------|------|---------|--------|
| `daily_return` | float64 | `(close - open) / open` | 1 day |
| `return_7d` | float64 | `close.pct_change(7)` | 7 days |
| `return_14d` | float64 | `close.pct_change(14)` | 14 days |
| `ma_7d` | float64 | `close.rolling(7).mean()` | 7 days |
| `ma_14d` | float64 | `close.rolling(14).mean()` | 14 days |
| `ma_30d` | float64 | `close.rolling(30).mean()` | 30 days |
| `volatility_7d` | float64 | `daily_return.rolling(7).std()` | 7 days |
| `volatility_14d` | float64 | `daily_return.rolling(14).std()` | 14 days |
| `volume_change_pct` | float64 | `volume.pct_change()` | 1 day |
| `rsi_14` | float64 | RSI formula (0–100) | 14 days |
| `macd` | float64 | `EMA(12) - EMA(26)` | 12/26 days |
| `macd_signal` | float64 | `EMA(macd, 9)` | 9 days |
| `macd_histogram` | float64 | `macd - macd_signal` | — |
| `bollinger_upper` | float64 | `MA(20) + 2σ` | 20 days |
| `bollinger_lower` | float64 | `MA(20) - 2σ` | 20 days |
| `bollinger_width` | float64 | `(upper - lower) / MA(20)` | 20 days |

### Sentiment Features (`src/features/sentiment_features.py`)

| Feature | Type | Formula |
|---------|------|---------|
| `avg_daily_sentiment` | float64 | Passed through from raw data |
| `positive_news_ratio` | float64 | `positive_count / total_articles` |
| `negative_news_ratio` | float64 | `negative_count / total_articles` |
| `neutral_news_ratio` | float64 | `neutral_count / total_articles` |
| `sentiment_momentum` | float64 | `avg_daily_sentiment.diff()` |
| `sentiment_avg_7d` | float64 | `avg_daily_sentiment.rolling(7).mean()` |
| `sentiment_avg_14d` | float64 | `avg_daily_sentiment.rolling(14).mean()` |

### Fear & Greed Features (`src/features/fear_greed_features.py`)

| Feature | Type | Formula |
|---------|------|---------|
| `fg_value` | int | Passed through from raw data |
| `fg_avg_7d` | float64 | `fg_value.rolling(7).mean()` |
| `fg_avg_14d` | float64 | `fg_value.rolling(14).mean()` |
| `fg_delta` | float64 | `fg_value.diff()` |

### Search Features (`src/features/search_features.py`)

| Feature | Type | Formula |
|---------|------|---------|
| `search_bitcoin` | float64 | Passed through from raw data |
| `search_btc` | float64 | Passed through from raw data |
| `search_growth_pct` | float64 | `search_bitcoin.pct_change()` |
| `search_momentum` | float64 | `search_growth_pct.rolling(7).mean()` |

---

## Target Variable

| Field | Type | Values | Definition |
|-------|------|--------|------------|
| `risk_label` | int | 0 or 1 | Binary risk classification |

**Construction:**
```
next_day_return = close.pct_change().shift(-1)
next_day_volatility = abs(next_day_return)
risk_label = 1 if next_day_volatility > 0.05 else 0
```

- **0 (Low Risk):** Next-day absolute return ≤ 5%
- **1 (High Risk):** Next-day absolute return > 5%

---

## Model Outputs

### Risk Score (`src/risk_engine/risk_scorer.py`)

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `risk_score` | float64 | 0–100 | Weighted ensemble probability × 100 |
| `risk_band` | string | — | Classification (Low/Moderate/High/Extreme Risk) |
| `risk_color` | string | — | Hex color code for visualization |
| `confidence` | float64 | 0–1 | Model agreement score |

### SHAP Values (`src/explainability/shap_explainer.py`)

| Field | Type | Description |
|-------|------|-------------|
| `shap_values` | array | Per-feature SHAP contribution values |
| `base_value` | float | Model baseline prediction |
| `mean_abs_shap` | dict | Feature → mean |SHAP value| mapping |

---

## Database Tables (`database/schema.sql`)

| Table | Primary Key | Description |
|-------|-------------|-------------|
| `market_data` | `date` | Raw OHLCV data |
| `fear_greed_index` | `date` | Daily Fear & Greed scores |
| `news_sentiment` | `date` | Aggregated daily sentiment |
| `google_trends` | `date` | Search interest data |
| `features` | `date` | Engineered feature matrix |
| `predictions` | `date` | Model predictions and risk scores |
| `model_performance` | `model_name` | Evaluation metrics |
