"""
Feature Importance Analysis
==============================
Extracts and ranks feature importance from trained models
using both model-native importance and SHAP-based importance.

Two complementary importance signals are combined:
1. **Native importance** — Random Forest and XGBoost provide
   ``feature_importances_`` (mean decrease in impurity / gain);
   Logistic Regression provides absolute coefficient magnitudes.
2. **SHAP importance** — mean |SHAP value| across the test set
   (computed elsewhere in :mod:`src.explainability.shap_explainer`).

Combining both views guards against the known pitfalls of
single-method importance (e.g. impurity-based bias toward
high-cardinality features).
"""

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.config import FEATURE_IMPORTANCE_FILE, REPORTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model-native feature importance
# ---------------------------------------------------------------------------

def get_model_native_importance(
    model: Any,
    feature_names: List[str],
    model_name: str,
) -> pd.DataFrame:
    """Extract model-native feature importance.

    The extraction strategy depends on the model type:

    - **Random Forest / XGBoost**: uses ``feature_importances_``
      (normalised, sum = 1).
    - **Logistic Regression**: uses ``abs(coef_[0])``, then
      normalises so that values sum to 1 for comparability.

    Args:
        model: A fitted scikit-learn–compatible classifier.
        feature_names: List of feature column names, in the same
            order used during training.
        model_name: Human-readable model identifier.

    Returns:
        DataFrame with columns ``[feature, importance, rank]``
        sorted by descending importance.

    Raises:
        AttributeError: If the model exposes neither
            ``feature_importances_`` nor ``coef_``.
    """
    logger.info("Extracting native importance for %s", model_name)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw = np.abs(model.coef_[0])
        total = raw.sum()
        importances = raw / total if total > 0 else raw
    else:
        raise AttributeError(
            f"Model '{model_name}' has no 'feature_importances_' or 'coef_' attribute."
        )

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })
    df.sort_values("importance", ascending=False, inplace=True)
    df["rank"] = range(1, len(df) + 1)
    df.reset_index(drop=True, inplace=True)

    logger.info(
        "%s — Top 5 native features: %s",
        model_name,
        list(df.head(5)[["feature", "importance"]].itertuples(index=False, name=None)),
    )

    return df


# ---------------------------------------------------------------------------
# Combine SHAP + native rankings
# ---------------------------------------------------------------------------

def combine_importance_rankings(
    shap_importance: Dict[str, float],
    native_importance: Dict[str, float],
) -> pd.DataFrame:
    """Combine SHAP and native importance rankings.

    Each feature receives two ranks (one per method).  The final
    ``avg_rank`` is the arithmetic mean of both, allowing a
    consensus ordering that is more robust than either method alone.

    Args:
        shap_importance: Dictionary mapping feature name → mean |SHAP|.
        native_importance: Dictionary mapping feature name → native
            importance score.

    Returns:
        DataFrame with columns
        ``[feature, shap_importance, native_importance, shap_rank,
        native_rank, avg_rank]`` sorted by ``avg_rank``.
    """
    logger.info("Combining SHAP and native importance rankings")

    all_features = sorted(
        set(list(shap_importance.keys()) + list(native_importance.keys()))
    )

    rows: List[Dict[str, Any]] = []
    for feat in all_features:
        rows.append({
            "feature": feat,
            "shap_importance": shap_importance.get(feat, 0.0),
            "native_importance": native_importance.get(feat, 0.0),
        })

    df = pd.DataFrame(rows)

    # Compute ranks (higher importance → lower rank number)
    df["shap_rank"] = (
        df["shap_importance"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    df["native_rank"] = (
        df["native_importance"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    df["avg_rank"] = ((df["shap_rank"] + df["native_rank"]) / 2).round(1)

    df.sort_values("avg_rank", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(
        "Combined rankings — Top 5 by avg_rank: %s",
        list(df.head(5)["feature"]),
    )

    return df


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_feature_importance(importance_data: Dict[str, Any]) -> None:
    """Save feature importance to JSON for dashboard consumption.

    Args:
        importance_data: Dictionary with per-model importance data.
            Values may contain pandas DataFrames — these are converted
            to lists of records before serialisation.
    """
    output_path = REPORTS_DIR / FEATURE_IMPORTANCE_FILE
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        """Recursively make the structure JSON-serialisable."""
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(i) for i in obj]
        return obj

    serialisable = _convert(importance_data)

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, default=str)

    logger.info("Feature importance saved → %s", output_path)
