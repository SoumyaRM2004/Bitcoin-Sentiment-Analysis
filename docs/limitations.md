# Limitations

> Bitcoin Risk Analytics — Known Limitations and Constraints

This document provides an honest assessment of the system's limitations to set appropriate expectations for users and stakeholders.

---

## Data Limitations

### L1: Limited Historical Window

**Limitation:** The model is trained on data from 2020 to present (~5-6 years).

**Impact:** The model has not observed the full range of market conditions (e.g., the 2017 bubble, the 2013 crash, pre-institutional era).

**Recommendation:** Extend data collection backward as more historical API data becomes available. Consider the model less reliable for predicting events without historical precedent.

---

### L2: Synthetic Fallback Data

**Limitation:** When Google Trends API or news data sources are unavailable, the system generates synthetic proxy data correlated with market movements.

**Impact:** Synthetic data does not contain genuine information about public interest or sentiment. It is a statistical approximation, not real signal.

**Recommendation:** Always prefer real data when available. Synthetic data should be treated as baseline noise, not predictive signal.

---

### L3: News Sentiment Coverage

**Limitation:** Crypto news datasets may have incomplete coverage, missing niche or regional sources.

**Impact:** Sentiment features may not fully capture the breadth of market opinion.

**Recommendation:** Supplement with social media sentiment (Twitter/Reddit) for production use.

---

### L4: Google Trends Relative Scale

**Limitation:** Google Trends data is relative (0-100 within the queried timeframe), not absolute.

**Impact:** Values are not directly comparable across different time windows. Re-querying with a different timeframe changes the baseline.

**Recommendation:** Use consistent timeframes. Treat trends as relative interest indicators, not absolute demand measures.

---

## Model Limitations

### L5: Cannot Predict Black Swan Events

**Limitation:** The model cannot predict unprecedented events (e.g., exchange collapses, regulatory bans, protocol failures).

**Impact:** These events cause the most extreme market movements but have no historical precedent for the model to learn from.

**Recommendation:** Use the system as one input to risk assessment, not the sole decision-maker. Maintain manual monitoring for qualitative risks.

---

### L6: Volatility Threshold Sensitivity

**Limitation:** The 5% volatility threshold is a design choice, not a statistical constant.

**Impact:** Changing the threshold significantly alters class balance and model behavior. A lower threshold (e.g., 3%) captures more events but reduces signal quality. A higher threshold (e.g., 8%) is more selective but may miss important moves.

**Recommendation:** Perform threshold sensitivity analysis. Consider using multiple thresholds for a more nuanced risk assessment.

---

### L7: Class Imbalance

**Limitation:** High-risk days (>5% move) represent a minority of trading days (~15-25%).

**Impact:** Models may be biased toward predicting the majority class (Low Risk) without mitigation.

**Mitigation Applied:** Class weight balancing, `scale_pos_weight`, and evaluation focus on recall and F1.

---

### L8: Temporal Concept Drift

**Limitation:** Market dynamics change over time. Relationships learned from 2020-2022 may not hold in 2025-2026.

**Impact:** Model performance may degrade over time without retraining.

**Recommendation:** Retrain models periodically (monthly or quarterly). Monitor prediction performance against actual outcomes.

---

### L9: Feature Multicollinearity

**Limitation:** Several features are derived from the same underlying data (e.g., `ma_7d`, `ma_14d`, `ma_30d` all come from closing price).

**Impact:** For Logistic Regression, this can inflate coefficient variance. For tree models, it can cause feature importance to be split across correlated features.

**Mitigation Applied:** SHAP values correctly attribute importance even with correlated features.

---

## System Limitations

### L10: Not Real-Time

**Limitation:** The system operates on daily data and provides next-day risk predictions. It does not process intraday data or provide real-time alerts.

**Impact:** Intraday volatility spikes (flash crashes within a day) are not detected.

**Recommendation:** For real-time risk monitoring, a separate system with streaming data infrastructure would be required.

---

### L11: No Authentication or Access Control

**Limitation:** The Flask dashboard has no user authentication.

**Impact:** Anyone with network access to the application can view and use it.

**Recommendation:** For production deployment, implement authentication (e.g., Flask-Login) and HTTPS.

---

### L12: Single Asset Focus

**Limitation:** The system is built specifically for Bitcoin (BTC-USD). It does not monitor other cryptocurrencies or cross-asset correlations.

**Impact:** May miss systemic risks that originate in other crypto assets (e.g., stablecoin depegging).

**Recommendation:** Extend to multi-asset monitoring for production use.

---

### L13: No Causal Analysis

**Limitation:** The system identifies correlations and patterns, not causal relationships.

**Impact:** Feature importance shows *what* predicts risk, not *why* risk occurs.

**Recommendation:** Use SHAP explanations as hypotheses for further investigation, not as causal claims.

---

## Performance Expectations

### Expected Baseline Performance

| Metric | Expected Range | Notes |
|--------|---------------|-------|
| Accuracy | 55-75% | Risk prediction is inherently difficult |
| Precision | 40-65% | Some false alarms expected |
| Recall | 50-75% | Priority metric for risk detection |
| F1 Score | 45-65% | Balance of precision and recall |
| ROC-AUC | 0.55-0.75 | Better than random (0.5) but not perfect |

**Important:** Financial markets are inherently unpredictable. A model that consistently achieves >80% accuracy on future data would be extraordinary and should be viewed with skepticism (possible overfitting or data leakage).
