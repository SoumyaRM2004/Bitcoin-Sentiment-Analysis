# Architecture Document

> Bitcoin Risk Analytics — System Architecture & Design Decisions

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │  Yahoo   │  │  Alt.me  │  │  News    │  │  Google Trends   │   │
│  │ Finance  │  │ Fear/    │  │ VADER /  │  │  (pytrends)      │   │
│  │ BTC-USD  │  │ Greed API│  │ FinBERT  │  │                  │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬─────────┘   │
│       │              │             │                  │             │
└───────┼──────────────┼─────────────┼──────────────────┼─────────────┘
        │              │             │                  │
        ▼              ▼             ▼                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     INGESTION LAYER (src/ingestion/)                │
│  market_data.py │ fear_greed.py │ news_sentiment.py │ google_trends│
│                     collector.py (orchestrator)                     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    VALIDATION LAYER (src/validation/)               │
│           data_quality.py  │  schema_validator.py                  │
│  Missing values │ Duplicates │ Date continuity │ Schema checks     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                 FEATURE ENGINEERING (src/features/)                 │
│  market_features │ sentiment_features │ fear_greed │ search_features│
│                  target_builder.py │ pipeline.py                    │
│                  26+ engineered features                           │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    MODELING LAYER (src/modeling/)                   │
│            trainer.py  │  evaluator.py                             │
│     Logistic Regression │ Random Forest │ XGBoost                  │
│  Accuracy │ Precision │ Recall │ F1 │ ROC-AUC │ Cross-Validation  │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                    ┌──────┴──────┐
                    ▼             ▼
┌────────────────────────┐ ┌─────────────────────────────────────────┐
│   EXPLAINABILITY       │ │          RISK ENGINE                    │
│   (src/explainability/)│ │      (src/risk_engine/)                 │
│ shap_explainer.py      │ │  risk_scorer.py                        │
│ feature_importance.py  │ │  Weighted ensemble → 0-100 score       │
│ Global + Local SHAP    │ │  Risk band classification              │
└───────────┬────────────┘ └───────────────┬─────────────────────────┘
            │                              │
            └──────────────┬───────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    FLASK APPLICATION (app/)                         │
│  app.py (factory) │ routes.py (endpoints)                          │
│  ┌──────────────────────────────────────────────────┐              │
│  │              EXECUTIVE DASHBOARD                  │             │
│  │  Risk Gauge │ Sentiment │ Market Attention        │             │
│  │  Price Charts │ Feature Importance │ Predictions  │             │
│  └──────────────────────────────────────────────────┘              │
│  API: /api/predict │ /api/dashboard-data │ /api/risk-history       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Design Decisions

### 1. Modular Layered Architecture

**Decision:** Separate the system into distinct layers (ingestion, validation, features, modeling, explainability, risk engine, dashboard).

**Rationale:** 
- Each layer has a single responsibility
- Layers can be tested independently
- Changes to one layer don't cascade to others
- Enables parallel development
- Follows clean architecture principles

**Alternatives Considered:**
- Monolithic notebook: Rejected — not maintainable, not testable
- Microservices: Over-engineered for this scope

---

### 2. Time-Based Train/Test Split

**Decision:** Use chronological split (first 80% train, last 20% test) instead of random splitting.

**Rationale:**
- Financial time series have temporal dependencies
- Random splitting would cause data leakage (future data in training set)
- TimeSeriesSplit for cross-validation ensures temporal integrity

**Risk:** Smaller effective test set. Mitigated by cross-validation.

---

### 3. Weighted Ensemble Risk Score

**Decision:** Combine model predictions using weighted average (XGBoost 50%, RF 30%, LR 20%) rather than using a single model.

**Rationale:**
- Reduces variance of individual model predictions
- XGBoost typically performs best → highest weight
- LR provides interpretability as sanity check
- Confidence metric based on model agreement

**Alternatives Considered:**
- Single best model: Lower robustness
- Stacking: More complex, marginal improvement for this use case

---

### 4. VADER as Default Sentiment Engine

**Decision:** Use VADER as the default sentiment analyzer with FinBERT as an optional upgrade.

**Rationale:**
- VADER: ~5MB, no GPU, fast, good for social/news text
- FinBERT: ~2.5GB with PyTorch, requires GPU for speed, better accuracy
- Most users should not need to download 2.5GB for sentiment analysis
- Both produce normalized scores that feed into the same feature pipeline

---

### 5. Synthetic Data Fallback

**Decision:** Generate synthetic sentiment and trends data when API calls fail.

**Rationale:**
- Google Trends rate-limits aggressively
- News datasets may not be available
- Pipeline should still run end-to-end for demonstration
- Synthetic data is clearly labeled and correlated with market movements

**Risk:** Synthetic data does not represent real-world signal. Documented in limitations.

---

### 6. Flask over FastAPI

**Decision:** Use Flask for the web application.

**Rationale:**
- Simpler template rendering (Jinja2 built-in)
- Project requirement specified Flask
- Dashboard is server-rendered, not a SPA
- No need for async endpoints at this scale

---

### 7. Volatility Threshold at 5%

**Decision:** Define "High Risk" as next-day absolute return exceeding 5%.

**Rationale:**
- Bitcoin's daily volatility averages 3-4%
- 5% represents ~1.5 standard deviations above the mean
- Captures genuinely unusual market movements
- Threshold is configurable via `config.py`

---

## Data Flow

```
1. COLLECT    Yahoo Finance → btc_market_data.csv
              Alternative.me → fear_greed_index.csv
              VADER/FinBERT → news_sentiment.csv
              Google Trends → google_trends.csv

2. VALIDATE   Schema checks + quality report per dataset

3. MERGE      Left-join all on date (market data as primary)
              → merged_dataset.csv

4. ENGINEER   Apply 26+ feature transformations
              Build target variable (risk_label)
              → features_dataset.csv

5. TRAIN      Logistic Regression, Random Forest, XGBoost
              → *.joblib model files

6. EVALUATE   5 metrics × 3 models + cross-validation
              → evaluation_report.json

7. EXPLAIN    SHAP TreeExplainer / LinearExplainer
              → shap_results.json, feature_importance.json

8. SCORE      Weighted ensemble → 0-100 risk score
              → historical_risk_scores.csv

9. SERVE      Flask dashboard at localhost:5000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Executive summary dashboard |
| `GET` | `/prediction` | Prediction interface |
| `POST` | `/api/predict` | Generate risk prediction |
| `GET` | `/api/dashboard-data` | Dashboard visualization data |
| `GET` | `/api/risk-history` | Historical risk scores |
| `GET` | `/api/model-performance` | Model evaluation metrics |

---

## Security Considerations

- No authentication (portfolio project scope)
- Secret key is environment-configurable
- Input validation on prediction API
- No PII stored or processed
- All data is publicly available market data
