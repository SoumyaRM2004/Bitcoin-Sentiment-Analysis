# Bitcoin Risk Analytics & Volatility Prediction Platform

> **Market Risk Detection and Early Warning Analytics System**

A production-grade predictive analytics platform that combines market behavior, investor sentiment, and public interest signals to detect elevated Bitcoin market risk conditions before they occur.

---

## Business Context

Financial institutions, trading firms, and risk management teams need early warning signals for volatile market conditions. Traditional forecasting relies mainly on price movements and technical indicators.

This system integrates **four complementary data sources** to create a comprehensive risk prediction framework:

| Data Source | Signal Type | Provider |
|-------------|-------------|----------|
| Bitcoin OHLCV | Market behavior | Yahoo Finance |
| Fear & Greed Index | Investor psychology | Alternative.me |
| Crypto News Headlines | Market sentiment | VADER / FinBERT |
| Google Trends | Public attention | Google Trends |

**The system does NOT predict Bitcoin price.** It predicts whether the market is likely to experience significant volatility, outputting a normalized **Risk Score (0–100)** with interpretable explanations.

---

## Architecture

```
bitcoin-risk-analytics/
├── config/              # Centralized configuration
│   └── config.py
├── src/
│   ├── ingestion/       # Data collection from external sources
│   ├── validation/      # Data quality & schema enforcement
│   ├── features/        # Feature engineering pipeline
│   ├── modeling/        # ML model training & evaluation
│   ├── explainability/  # SHAP-based model explanations
│   ├── risk_engine/     # Normalized risk scoring (0-100)
│   └── utils/           # Logging, helpers
├── app/                 # Flask web application
│   ├── templates/       # Jinja2 HTML templates
│   ├── static/          # CSS, JavaScript
│   ├── app.py           # Application factory
│   └── routes.py        # Routes & API endpoints
├── scripts/             # Pipeline & app launchers
├── database/            # SQL schema & analytical queries
├── data/                # Raw, processed, and model artifacts
├── docs/                # Project documentation
├── reports/             # Generated reports
└── tests/               # Test suite
```

### Layer Responsibilities

| Layer | Module | Responsibility |
|-------|--------|----------------|
| **Ingestion** | `src/ingestion/` | Collect data from 4 external sources |
| **Validation** | `src/validation/` | Schema enforcement, quality checks, date continuity |
| **Features** | `src/features/` | 26+ engineered features across 4 categories |
| **Modeling** | `src/modeling/` | Train LR, RF, XGBoost; evaluate with 5 metrics |
| **Explainability** | `src/explainability/` | SHAP global & local explanations |
| **Risk Engine** | `src/risk_engine/` | Weighted ensemble → 0-100 risk score |
| **Dashboard** | `app/` | Professional executive dashboard |

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd bitcoin-risk-analytics

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Optional: Install FinBERT for better sentiment analysis
pip install transformers torch
```

### Run the Full Pipeline

```bash
python scripts/run_pipeline.py
```

This will:
1. Collect data from all 4 sources
2. Validate data quality
3. Engineer 26+ features
4. Train 3 ML models (LR, RF, XGBoost)
5. Generate SHAP explanations
6. Compute historical risk scores
7. Save all artifacts to `data/`

### Launch the Dashboard

```bash
python scripts/run_app.py
```

Open `http://localhost:5000` to access the executive dashboard.

---

## Feature Engineering

### Market Features (16)

| Feature | Description |
|---------|-------------|
| `daily_return` | Daily close-to-open return |
| `return_7d`, `return_14d` | Multi-day returns |
| `ma_7d`, `ma_14d`, `ma_30d` | Simple moving averages |
| `volatility_7d`, `volatility_14d` | Rolling standard deviation |
| `volume_change_pct` | Day-over-day volume change |
| `rsi_14` | 14-period Relative Strength Index |
| `macd`, `macd_signal`, `macd_histogram` | MACD indicator suite |
| `bollinger_upper`, `bollinger_lower`, `bollinger_width` | Bollinger Bands |

### Sentiment Features (7)

| Feature | Description |
|---------|-------------|
| `avg_daily_sentiment` | Mean sentiment score per day |
| `positive_news_ratio` | Fraction of positive headlines |
| `negative_news_ratio` | Fraction of negative headlines |
| `neutral_news_ratio` | Fraction of neutral headlines |
| `sentiment_momentum` | Day-over-day sentiment change |
| `sentiment_avg_7d`, `sentiment_avg_14d` | Rolling sentiment averages |

### Fear & Greed Features (4)

| Feature | Description |
|---------|-------------|
| `fg_value` | Daily Fear & Greed score (0-100) |
| `fg_avg_7d`, `fg_avg_14d` | Rolling averages |
| `fg_delta` | Day-over-day change |

### Search Features (4)

| Feature | Description |
|---------|-------------|
| `search_bitcoin`, `search_btc` | Google Trends interest |
| `search_growth_pct` | Search interest growth rate |
| `search_momentum` | Rolling average of growth |

---

## Models

| Model | Purpose | Key Strength |
|-------|---------|--------------|
| **Logistic Regression** | Interpretable baseline | Feature coefficient analysis |
| **Random Forest** | Non-linear relationships | Robust to outliers |
| **XGBoost** | Maximum predictive power | Gradient boosting performance |

### Evaluation Metrics

- Accuracy, Precision, Recall, F1 Score
- ROC-AUC
- Confusion Matrix
- 5-Fold Time Series Cross-Validation

### Risk Score Engine

The final risk score is a **weighted ensemble**:

```
Risk Score = 0.5 × XGBoost_prob + 0.3 × RF_prob + 0.2 × LR_prob
```

Normalized to 0–100 and classified into risk bands:

| Band | Score Range | Color |
|------|-------------|-------|
| Low Risk | 0–25 | 🟢 Green |
| Moderate Risk | 25–50 | 🟡 Yellow |
| High Risk | 50–75 | 🟠 Orange |
| Extreme Risk | 75–100 | 🔴 Red |

---

## Dashboard

The web dashboard provides 7 key visualization areas:

1. **Risk Speedometer** — Real-time 0-100 gauge
2. **Sentiment Gauge** — Fear & Greed visualization
3. **Market Attention** — Google Trends interest gauge
4. **Volatility Trends** — Historical price & risk overlay
5. **Feature Importance** — SHAP-based rankings
6. **Prediction Confidence** — Model agreement metrics
7. **Historical Risk Tracking** — Time series of risk scores

---

## Technology Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **Data** | pandas, NumPy |
| **ML** | scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **NLP** | VADER, FinBERT (optional) |
| **Web** | Flask, Plotly.js |
| **Database** | SQLite |

---

## Project Status

| Component | Status |
|-----------|--------|
| Data Ingestion | ✅ Complete |
| Data Validation | ✅ Complete |
| Feature Engineering | ✅ Complete |
| Model Training | ✅ Complete |
| Explainability | ✅ Complete |
| Risk Engine | ✅ Complete |
| Dashboard | ✅ Complete |
| Documentation | ✅ Complete |

---

## License

This project is for portfolio and educational purposes.

## Author

Built as a portfolio project demonstrating expertise in:
- Predictive Modeling & Risk Analytics
- Feature Engineering & Statistical Analysis
- Machine Learning & Explainable AI
- Full-Stack Data Application Development
- SQL Analytics & Data Engineering
