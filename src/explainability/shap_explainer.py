"""
SHAP Explainability Module
=============================
Provides global and local explanations for model predictions.
Uses TreeExplainer for tree-based models (RF, XGBoost)
and LinearExplainer for Logistic Regression.

SHAP (SHapley Additive exPlanations) values decompose each
prediction into per-feature contributions, enabling both
global importance rankings and single-instance "why" explanations.
"""

import json
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from config.config import REPORTS_DIR, SHAP_RESULTS_FILE
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Tree-based explainability (RF, XGBoost)
# ---------------------------------------------------------------------------

def explain_tree_model(
    model: Any,
    X: pd.DataFrame,
    model_name: str,
) -> Dict[str, Any]:
    """Generate SHAP explanations for a tree-based model.

    Uses ``shap.TreeExplainer`` for exact, fast computation that
    exploits the tree structure.

    Args:
        model: A fitted tree-based classifier (RandomForest or XGBoost).
        X: Feature matrix to explain (typically the test set).
        model_name: Human-readable model identifier.

    Returns:
        Dictionary with keys:
        - ``shap_values`` — np.ndarray of shape ``(n_samples, n_features)``
        - ``base_value`` — expected model output over the training set
        - ``feature_names`` — list of feature column names
        - ``mean_abs_shap`` — dict mapping feature name → mean |SHAP|
    """
    logger.info("Computing SHAP values for %s (TreeExplainer)", model_name)
    t0 = time.time()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary classifiers TreeExplainer may return a list [class0, class1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class-1 (High Risk) explanations

    base_value = float(
        explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        and len(explainer.expected_value) > 1
        else explainer.expected_value
    )

    feature_names: List[str] = list(X.columns)
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_abs_shap: Dict[str, float] = {
        feat: float(val) for feat, val in zip(feature_names, mean_abs)
    }

    elapsed = time.time() - t0
    logger.info(
        "SHAP values computed for %s: %d samples × %d features (%.2f s)",
        model_name,
        shap_values.shape[0],
        shap_values.shape[1],
        elapsed,
    )

    return {
        "shap_values": shap_values,
        "base_value": base_value,
        "feature_names": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }


# ---------------------------------------------------------------------------
# Linear model explainability
# ---------------------------------------------------------------------------

def explain_linear_model(
    model: Any,
    X: pd.DataFrame,
    scaler: Any = None,
) -> Dict[str, Any]:
    """Generate SHAP explanations for Logistic Regression.

    Uses ``shap.LinearExplainer`` which computes exact attributions
    under the assumption of feature independence.

    Args:
        model: A fitted ``LogisticRegression`` instance.
        X: Feature matrix to explain.
        scaler: Optional fitted ``StandardScaler``.  If supplied,
            ``X`` is transformed before explanation so the model
            receives data on the training scale.

    Returns:
        Same dictionary structure as :func:`explain_tree_model`.
    """
    logger.info("Computing SHAP values for logistic_regression (LinearExplainer)")
    t0 = time.time()

    X_input = scaler.transform(X) if scaler is not None else X

    # Build masker from the input data
    masker = shap.maskers.Independent(X_input)
    explainer = shap.LinearExplainer(model, masker)
    shap_values = explainer.shap_values(X_input)

    base_value = float(
        explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        and len(explainer.expected_value) > 1
        else explainer.expected_value
    )

    feature_names: List[str] = list(X.columns)
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_abs_shap: Dict[str, float] = {
        feat: float(val) for feat, val in zip(feature_names, mean_abs)
    }

    elapsed = time.time() - t0
    logger.info(
        "SHAP values computed for logistic_regression: %d samples × %d features (%.2f s)",
        shap_values.shape[0],
        shap_values.shape[1],
        elapsed,
    )

    return {
        "shap_values": shap_values,
        "base_value": base_value,
        "feature_names": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }


# ---------------------------------------------------------------------------
# Top features extraction
# ---------------------------------------------------------------------------

def get_top_features(
    shap_results: Dict[str, Any],
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    """Extract top *N* features by mean absolute SHAP value.

    Args:
        shap_results: Dictionary produced by :func:`explain_tree_model`
            or :func:`explain_linear_model`.
        top_n: Number of features to return.

    Returns:
        List of dicts, each with ``feature``, ``importance``, and ``rank``.
    """
    mean_abs_shap = shap_results["mean_abs_shap"]
    sorted_feats = sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)

    top_features = [
        {"feature": name, "importance": round(val, 6), "rank": idx + 1}
        for idx, (name, val) in enumerate(sorted_feats[:top_n])
    ]

    logger.info(
        "Top %d features by SHAP: %s",
        top_n,
        [(f["feature"], f["importance"]) for f in top_features],
    )
    return top_features


# ---------------------------------------------------------------------------
# Single-prediction explanation
# ---------------------------------------------------------------------------

def explain_single_prediction(
    model: Any,
    X_single: pd.DataFrame,
    model_name: str,
    scaler: Any = None,
) -> Dict[str, Any]:
    """Generate a local SHAP explanation for a single prediction.

    Args:
        model: Fitted classifier.
        X_single: Single-row DataFrame with the same features used
            in training.
        model_name: Human-readable identifier.
        scaler: Optional fitted ``StandardScaler`` (Logistic Regression).

    Returns:
        Dictionary with:
        - ``prediction`` — int (0 or 1)
        - ``probability`` — float (probability of class 1)
        - ``shap_values`` — dict mapping feature → SHAP value
        - ``base_value`` — float
        - ``top_positive_drivers`` — features pushing toward High Risk
        - ``top_negative_drivers`` — features pushing toward Low Risk
    """
    logger.info("Explaining single prediction for %s", model_name)

    X_input = scaler.transform(X_single) if scaler is not None else X_single

    # Choose explainer
    if model_name == "logistic_regression":
        masker = shap.maskers.Independent(X_input)
        explainer = shap.LinearExplainer(model, masker)
    else:
        explainer = shap.TreeExplainer(model)

    sv = explainer.shap_values(X_input)
    if isinstance(sv, list):
        sv = sv[1]  # class-1

    base_value = float(
        explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        and len(explainer.expected_value) > 1
        else explainer.expected_value
    )

    # Prediction and probability
    pred = int(model.predict(X_input)[0])
    proba = float(
        model.predict_proba(X_input)[0, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_input)[0]
    )

    feature_names: List[str] = list(X_single.columns)
    shap_dict: Dict[str, float] = {
        feat: float(val) for feat, val in zip(feature_names, sv[0])
    }

    # Split into positive (→ High Risk) and negative (→ Low Risk) drivers
    sorted_pairs = sorted(shap_dict.items(), key=lambda kv: kv[1], reverse=True)
    top_positive = [
        {"feature": f, "shap_value": round(v, 6)}
        for f, v in sorted_pairs if v > 0
    ][:5]
    top_negative = [
        {"feature": f, "shap_value": round(v, 6)}
        for f, v in reversed(sorted_pairs) if v < 0
    ][:5]

    logger.info(
        "%s prediction=%d  prob=%.4f  top_pos=%s  top_neg=%s",
        model_name,
        pred,
        proba,
        [d["feature"] for d in top_positive],
        [d["feature"] for d in top_negative],
    )

    return {
        "prediction": pred,
        "probability": proba,
        "shap_values": shap_dict,
        "base_value": base_value,
        "top_positive_drivers": top_positive,
        "top_negative_drivers": top_negative,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_shap_results(results: Dict[str, Any]) -> None:
    """Save SHAP results to JSON for dashboard consumption.

    Numpy arrays are converted to nested Python lists for JSON
    serialisation.

    Args:
        results: Combined SHAP results dictionary (typically one entry
            per model).
    """
    report_path = REPORTS_DIR / SHAP_RESULTS_FILE
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        """Recursively convert numpy types to JSON-serialisable types."""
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

    serialisable = _convert(results)

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, default=str)

    logger.info("SHAP results saved → %s", report_path)


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_explainability_pipeline(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:
    """Run SHAP analysis on all models and return combined results.

    Args:
        models: Dictionary mapping model name to model object (or
            ``(model, scaler)`` tuple for Logistic Regression).
        X_test: Test feature matrix to explain.

    Returns:
        Dictionary mapping model name → SHAP results dict.  Each
        entry also includes ``top_features`` (top 10 by mean |SHAP|).
    """
    logger.info("=" * 60)
    logger.info("RUNNING EXPLAINABILITY PIPELINE")
    logger.info("=" * 60)

    t0 = time.time()
    all_results: Dict[str, Dict[str, Any]] = {}

    for name, obj in models.items():
        try:
            if name == "logistic_regression":
                model, scaler = obj
                res = explain_linear_model(model, X_test, scaler=scaler)
            else:
                model = obj
                res = explain_tree_model(model, X_test, name)

            res["top_features"] = get_top_features(res, top_n=10)
            all_results[name] = res

        except Exception as exc:
            logger.error(
                "SHAP analysis failed for %s: %s", name, exc, exc_info=True
            )
            all_results[name] = {"error": str(exc)}

    # Persist
    save_shap_results(all_results)

    elapsed = time.time() - t0
    logger.info("Explainability pipeline completed in %.2f s", elapsed)

    return all_results
