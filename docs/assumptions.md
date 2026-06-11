# Assumptions

> Bitcoin Risk Analytics — Documented Assumptions

Every model and analytical system operates under assumptions. This document makes them explicit so users understand the conditions under which the system is valid.

---

## Data Assumptions

### A1: Data Availability

**Assumption:** Yahoo Finance, Alternative.me API, and Google Trends will continue to provide data in their current format.

**Risk:** API changes or discontinuation would break the ingestion layer.

**Mitigation:** Cached data, fallback synthetic generation, modular ingestion design.

---

### A2: Daily Granularity Is Sufficient

**Assumption:** Daily-level data captures the relevant market dynamics for risk prediction.

**Risk:** Intraday volatility spikes (flash crashes) are not captured.

**Mitigation:** This system targets next-day risk, not intraday. For intraday analysis, a separate system with minute-level data would be required.

---

### A3: Market Data Quality

**Assumption:** Yahoo Finance provides accurate, adjusted OHLCV data for BTC-USD.

**Risk:** Data provider errors, missing days, or retroactive adjustments.

**Mitigation:** Validation layer checks for schema compliance, missing values, and outliers.

---

### A4: Sentiment Reflects Market Mood

**Assumption:** News headline sentiment (scored by VADER/FinBERT) correlates with actual market sentiment.

**Risk:** Headlines may not represent overall market mood. Sentiment models may misinterpret crypto-specific language.

**Mitigation:** Aggregate daily sentiment smooths individual misclassifications. Rolling averages further reduce noise.

---

## Modeling Assumptions

### A5: Historical Patterns Persist

**Assumption:** Relationships between features and risk labels observed in training data will continue in the future.

**Risk:** Regime changes (e.g., regulatory shifts, major adoption events) could invalidate learned patterns.

**Mitigation:** Regular retraining, monitoring for concept drift, configurable threshold.

---

### A6: Binary Risk Classification

**Assumption:** A binary classification (High Risk / Low Risk) is a useful simplification of market conditions.

**Risk:** Real risk exists on a spectrum. Binary labels lose nuance.

**Mitigation:** The risk score engine outputs a continuous 0-100 score. The binary label is only used for model training.

---

### A7: 5% Volatility Threshold

**Assumption:** A 5% absolute daily return is a meaningful boundary between "normal" and "high risk" market conditions.

**Risk:** The threshold is somewhat arbitrary. Different stakeholders may have different risk tolerances.

**Mitigation:** Threshold is configurable in `config/config.py`. Sensitivity analysis should be performed for production use.

---

### A8: Feature Independence

**Assumption:** The engineered features provide sufficiently independent signals to the models.

**Risk:** Correlated features (e.g., `ma_7d` and `ma_14d`) may lead to multicollinearity in Logistic Regression.

**Mitigation:** Tree-based models (RF, XGBoost) are robust to correlated features. LR uses regularization. SHAP handles feature interactions.

---

### A9: No Data Leakage

**Assumption:** The time-based train/test split and feature engineering pipeline prevent data leakage.

**Risk:** Leakage would inflate evaluation metrics and degrade real-world performance.

**Mitigation:** 
- Strict chronological split (no shuffling)
- TimeSeriesSplit cross-validation
- Forward-looking features use `.shift(-1)` which is dropped from training features
- Rolling features use only past data

---

## System Assumptions

### A10: Ensemble Stability

**Assumption:** The weighted ensemble (50% XGBoost, 30% RF, 20% LR) provides more stable predictions than any single model.

**Risk:** If one model is significantly wrong, it can drag down the ensemble.

**Mitigation:** Confidence score based on model agreement flags divergent predictions.

---

### A11: Stationarity

**Assumption:** The statistical properties of Bitcoin market data are approximately stationary over the training period.

**Risk:** Bitcoin has undergone multiple regime changes (bull/bear cycles, halving events).

**Mitigation:** Using a 5+ year training window captures multiple regimes. Features like rolling averages adapt to changing conditions.

---

### A12: Fear & Greed as Contrarian Signal

**Assumption:** Extreme Fear and Extreme Greed readings are meaningful risk indicators.

**Risk:** The Fear & Greed Index is itself a composite of multiple signals, introducing potential redundancy with other features.

**Mitigation:** SHAP analysis quantifies the actual predictive contribution of Fear & Greed features.
