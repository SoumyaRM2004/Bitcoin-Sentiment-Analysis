"""
Risk Score Engine
===================
Converts model probability outputs into a normalised 0–100 risk score
and classifies into risk bands.

The risk score combines:
1. Primary model prediction probability (XGBoost, weighted 0.5)
2. Random Forest probability (weighted 0.3)
3. Logistic Regression probability (weighted 0.2)

This ensemble approach provides more stable risk estimates
than any single model because model disagreement is averaged
out and the confidence metric signals when the ensemble is
uncertain.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.config import RISK_BAND_COLORS, RISK_BANDS, RISK_SCORE_MAX, RISK_SCORE_MIN
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_WEIGHTS: Dict[str, float] = {
    "xgboost": 0.5,
    "random_forest": 0.3,
    "logistic_regression": 0.2,
}


# ---------------------------------------------------------------------------
# Core scoring
# ---------------------------------------------------------------------------

def compute_risk_score(
    models: Dict[str, Any],
    features: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute a weighted ensemble risk score (0–100).

    Each model produces a probability of class 1 (High Risk).
    The weighted average of these probabilities is scaled to the
    ``[RISK_SCORE_MIN, RISK_SCORE_MAX]`` range and then classified
    into a named risk band.

    Args:
        models: Dictionary of trained model objects.  Logistic
            Regression is expected as ``(model, scaler)`` tuple.
        features: DataFrame with feature values.  May be a single row
            or multiple rows.  For multi-row inputs only the **first
            row** is used (call :func:`compute_historical_risk_scores`
            for batch scoring).

    Returns:
        Dictionary with:
        - ``risk_score`` — float in [0, 100]
        - ``risk_band`` — e.g. ``"High Risk"``
        - ``risk_color`` — hex colour string
        - ``model_probabilities`` — dict mapping model name → float
        - ``confidence`` — float in [0, 1] (model agreement)
    """
    # Ensure single row (use first row if multiple)
    row = features.iloc[[0]] if len(features) > 0 else features

    model_probabilities: Dict[str, float] = {}

    for name, obj in models.items():
        try:
            if name == "logistic_regression":
                model, scaler = obj
                X_input = scaler.transform(row)
            else:
                model = obj
                X_input = row

            prob = float(model.predict_proba(X_input)[0, 1])
            model_probabilities[name] = prob
        except Exception as exc:
            logger.warning(
                "Probability extraction failed for %s: %s — skipping",
                name,
                exc,
            )

    if not model_probabilities:
        logger.error("No model probabilities could be computed.")
        return {
            "risk_score": 50.0,
            "risk_band": "Moderate Risk",
            "risk_color": RISK_BAND_COLORS.get("Moderate Risk", "#ffd700"),
            "model_probabilities": {},
            "confidence": 0.0,
        }

    # Weighted average probability
    total_weight = sum(
        MODEL_WEIGHTS.get(name, 0.0) for name in model_probabilities
    )
    if total_weight == 0:
        total_weight = 1.0  # safety

    raw_score = sum(
        MODEL_WEIGHTS.get(name, 0.0) * prob
        for name, prob in model_probabilities.items()
    ) / total_weight

    # Normalise to [RISK_SCORE_MIN, RISK_SCORE_MAX]
    risk_score = float(
        RISK_SCORE_MIN + raw_score * (RISK_SCORE_MAX - RISK_SCORE_MIN)
    )
    risk_score = float(np.clip(risk_score, RISK_SCORE_MIN, RISK_SCORE_MAX))

    # Risk band classification
    band_name, band_color = classify_risk_band(risk_score)

    # Confidence metric
    confidence = compute_model_confidence(model_probabilities)

    logger.info(
        "Risk score=%.1f  band=%s  confidence=%.2f  probs=%s",
        risk_score,
        band_name,
        confidence,
        {k: round(v, 4) for k, v in model_probabilities.items()},
    )

    return {
        "risk_score": round(risk_score, 2),
        "risk_band": band_name,
        "risk_color": band_color,
        "model_probabilities": {
            k: round(v, 6) for k, v in model_probabilities.items()
        },
        "confidence": round(confidence, 4),
    }


# ---------------------------------------------------------------------------
# Risk band classification
# ---------------------------------------------------------------------------

def classify_risk_band(score: float) -> Tuple[str, str]:
    """Map a numeric risk score to its named risk band and colour.

    The bands are defined in ``config.config.RISK_BANDS`` and colours
    in ``config.config.RISK_BAND_COLORS``.

    Args:
        score: Risk score in [0, 100].

    Returns:
        Tuple of ``(band_name, hex_colour)``.
    """
    for band_name, (low, high) in RISK_BANDS.items():
        if low <= score < high:
            return band_name, RISK_BAND_COLORS.get(band_name, "#ffffff")

    # Edge case: score == RISK_SCORE_MAX (100) falls into the last band
    last_band = list(RISK_BANDS.keys())[-1]
    return last_band, RISK_BAND_COLORS.get(last_band, "#ffffff")


# ---------------------------------------------------------------------------
# Historical batch scoring
# ---------------------------------------------------------------------------

def compute_historical_risk_scores(
    models: Dict[str, Any],
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute risk scores for the entire historical dataset.

    Each row of ``features_df`` is scored independently, producing
    a time series of risk scores suitable for trend visualisation.

    Args:
        models: Dictionary of trained model objects.
        features_df: Feature matrix with one row per time step.
            If a ``date`` column exists it is carried through to the
            output.

    Returns:
        DataFrame with columns ``[date, risk_score, risk_band,
        risk_color]``.  ``date`` is omitted if the input has no
        date column.
    """
    logger.info(
        "Computing historical risk scores for %d time steps", len(features_df)
    )
    t0 = time.time()

    records: List[Dict[str, Any]] = []

    # Pre-compute all model probabilities in bulk for efficiency
    bulk_probs: Dict[str, np.ndarray] = {}
    for name, obj in models.items():
        try:
            if name == "logistic_regression":
                model, scaler = obj
                X_input = scaler.transform(features_df)
            else:
                model = obj
                X_input = features_df
            bulk_probs[name] = model.predict_proba(X_input)[:, 1]
        except Exception as exc:
            logger.warning("Bulk predict failed for %s: %s", name, exc)

    if not bulk_probs:
        logger.error("No bulk probabilities — returning empty DataFrame.")
        return pd.DataFrame(columns=["date", "risk_score", "risk_band", "risk_color"])

    # Weighted ensemble per row
    total_weight = sum(MODEL_WEIGHTS.get(n, 0.0) for n in bulk_probs)
    if total_weight == 0:
        total_weight = 1.0

    n_rows = len(features_df)
    for i in range(n_rows):
        raw_score = sum(
            MODEL_WEIGHTS.get(name, 0.0) * probs[i]
            for name, probs in bulk_probs.items()
        ) / total_weight

        risk_score = float(
            RISK_SCORE_MIN + raw_score * (RISK_SCORE_MAX - RISK_SCORE_MIN)
        )
        risk_score = float(np.clip(risk_score, RISK_SCORE_MIN, RISK_SCORE_MAX))
        band_name, band_color = classify_risk_band(risk_score)

        record: Dict[str, Any] = {
            "risk_score": round(risk_score, 2),
            "risk_band": band_name,
            "risk_color": band_color,
        }
        records.append(record)

    result_df = pd.DataFrame(records)

    # Carry forward date column if available
    if "date" in features_df.columns:
        result_df.insert(0, "date", features_df["date"].values)
    elif features_df.index.name == "date":
        result_df.insert(0, "date", features_df.index.values)

    elapsed = time.time() - t0
    logger.info(
        "Historical risk scores computed: %d rows (%.2f s)", len(result_df), elapsed
    )

    # Log band distribution
    band_counts = result_df["risk_band"].value_counts().to_dict()
    logger.info("Risk band distribution: %s", band_counts)

    return result_df


# ---------------------------------------------------------------------------
# Confidence metric
# ---------------------------------------------------------------------------

def compute_model_confidence(probabilities: Dict[str, float]) -> float:
    """Compute confidence as 1 − coefficient of variation of model
    probabilities.

    When all models agree the coefficient of variation is near zero
    and confidence approaches 1.  High disagreement lowers confidence.

    Args:
        probabilities: Dictionary mapping model name → probability
            of class 1 (High Risk).

    Returns:
        Confidence score in [0, 1].  Values are clipped so that
        negative results (extreme disagreement) map to 0.
    """
    if len(probabilities) < 2:
        return 1.0  # single model → no disagreement possible

    vals = np.array(list(probabilities.values()))
    mean_val = vals.mean()

    if mean_val == 0:
        return 0.0

    cv = vals.std() / mean_val  # coefficient of variation
    confidence = float(np.clip(1.0 - cv, 0.0, 1.0))
    return confidence
