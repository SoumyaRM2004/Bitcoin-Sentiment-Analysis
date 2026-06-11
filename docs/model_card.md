# Model Card

> Bitcoin Risk Analytics — Model Documentation

Following the [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) framework.

---

## Model Details

### Overview

| Property | Value |
|----------|-------|
| **Task** | Binary classification (High Risk vs. Low Risk) |
| **Target** | `risk_label` (1 = High Risk, 0 = Low Risk) |
| **Output** | Probability of high risk → normalized to 0-100 Risk Score |
| **Ensemble** | Weighted average of 3 models |
| **Framework** | scikit-learn 1.3+, XGBoost 2.0+ |

### Models

#### 1. Logistic Regression (Baseline)

| Parameter | Value |
|-----------|-------|
| `solver` | lbfgs |
| `class_weight` | balanced |
| `max_iter` | 1000 |
| `random_state` | 42 |

**Role:** Interpretable baseline. Provides feature coefficient analysis and serves as a sanity check against more complex models.

**Preprocessing:** StandardScaler applied to features before training.

#### 2. Random Forest

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |
| `class_weight` | balanced |
| `n_jobs` | -1 |
| `random_state` | 42 |

**Role:** Non-linear relationship capture. Robust to outliers and provides native feature importance.

#### 3. XGBoost (Primary)

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 200 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `eval_metric` | logloss |
| `random_state` | 42 |

**Role:** Primary predictive model. Highest expected accuracy. Scale_pos_weight computed dynamically from class distribution.

### Ensemble Weights

| Model | Weight | Justification |
|-------|--------|---------------|
| XGBoost | 0.50 | Typically highest performance on tabular data |
| Random Forest | 0.30 | Complementary predictions, robust generalization |
| Logistic Regression | 0.20 | Regularization effect, interpretability anchor |

---

## Intended Use

### Primary Use Cases
- Early warning system for elevated Bitcoin market risk
- Portfolio risk monitoring for crypto-exposed positions
- Market condition classification for risk management teams
- Research and analysis of market risk factors

### Out-of-Scope Uses
- **NOT** a trading signal generator
- **NOT** a price prediction tool
- **NOT** suitable for real-time trading decisions without additional validation
- **NOT** intended for regulatory compliance reporting

---

## Training Data

### Source Description

| Dataset | Records | Date Range | Source |
|---------|---------|------------|--------|
| BTC OHLCV | ~2,000+ | 2020-01 to present | Yahoo Finance |
| Fear & Greed | ~2,000+ | 2020-01 to present | Alternative.me |
| News Sentiment | ~2,000+ | 2020-01 to present | VADER-scored |
| Google Trends | ~2,000+ | 2020-01 to present | Google Trends |

### Target Distribution

Bitcoin's daily volatility averages 3-4%. With a 5% threshold:
- Expected ~15-25% of days classified as High Risk
- Class imbalance handled via `class_weight='balanced'` and `scale_pos_weight`

### Data Split

| Split | Method | Ratio |
|-------|--------|-------|
| Train | First N rows (chronological) | 80% |
| Test | Last N rows (chronological) | 20% |
| CV | TimeSeriesSplit | 5 folds |

**Important:** No random shuffling. Temporal ordering is preserved to prevent data leakage.

---

## Features

### Feature Categories

| Category | Count | Examples |
|----------|-------|---------|
| Market | 16 | Returns, volatility, RSI, MACD, Bollinger |
| Sentiment | 7 | Daily sentiment, ratios, momentum |
| Fear & Greed | 4 | Value, rolling averages, delta |
| Search | 4 | Interest, growth, momentum |
| **Total** | **31** | |

See [data_dictionary.md](data_dictionary.md) for complete field definitions.

---

## Evaluation Metrics

### Primary Metrics

| Metric | Definition | Why It Matters |
|--------|-----------|----------------|
| **Accuracy** | Correct predictions / total | Overall performance |
| **Precision** | TP / (TP + FP) | Avoiding false alarms |
| **Recall** | TP / (TP + FN) | Catching real high-risk events |
| **F1 Score** | Harmonic mean of P & R | Balance of precision and recall |
| **ROC-AUC** | Area under ROC curve | Discrimination ability |

### Secondary Metrics

- Confusion matrix (TP, FP, TN, FN)
- Cross-validation mean and standard deviation
- Per-fold performance stability

### Metric Priority

For a **risk detection** system, **Recall** is prioritized over Precision. Missing a high-risk event (false negative) is more costly than a false alarm (false positive).

---

## Explainability

### Global Explanations

- **SHAP Summary:** Mean absolute SHAP values per feature across all test predictions
- **Feature Importance:** Both SHAP-based and model-native importance rankings
- **Top Risk Drivers:** Ranked list of features most predictive of high risk

### Local Explanations

- **Per-Prediction SHAP:** Waterfall chart showing each feature's contribution
- **Positive Drivers:** Features pushing prediction toward High Risk
- **Negative Drivers:** Features pushing prediction toward Low Risk
- **Base Value:** Model's default prediction before feature influence

---

## Ethical Considerations

### Fairness
- The model operates on market data, not on individual users
- No demographic or personal data is used
- Risk scores are objective market condition assessments

### Transparency
- All features are interpretable and documented
- SHAP explanations provided for every prediction
- Model parameters and training process are fully documented

### Misuse Prevention
- System is framed as risk analytics, not trading advice
- Risk scores are probabilistic, not deterministic
- Documentation explicitly states out-of-scope uses

---

## Limitations

See [limitations.md](limitations.md) for detailed discussion.

### Key Limitations
1. Trained on limited historical period (2020-present)
2. Cannot predict black swan events
3. Synthetic fallback data may reduce signal quality
4. 5% volatility threshold is arbitrary and configurable
5. Model assumes historical patterns continue
