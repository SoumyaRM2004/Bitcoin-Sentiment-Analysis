"""
Model Evaluation Framework
============================
Computes classification metrics, generates confusion matrices,
ROC curves, and cross-validation scores for model comparison.

Every evaluation result is serialised to a JSON report so the
Streamlit / Flask dashboard can consume it without re-running
the models.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from config.config import CV_FOLDS, EVALUATION_REPORT_FILE, REPORTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    scaler: Any = None,
) -> Dict[str, Any]:
    """Evaluate a single model and return comprehensive metrics.

    If a *scaler* is supplied (used for Logistic Regression), ``X_test``
    is transformed before prediction so that the model receives data on
    the same scale it was trained with.

    Args:
        model: A fitted scikit-learn–compatible classifier.
        X_test: Test feature matrix.
        y_test: True test labels.
        model_name: Human-readable model identifier (used in logging
            and in the returned dictionary).
        scaler: Optional fitted ``StandardScaler`` for feature
            transformation.

    Returns:
        Dictionary containing:
        - ``accuracy``, ``precision``, ``recall``, ``f1``, ``roc_auc``
        - ``confusion_matrix`` (list of lists)
        - ``classification_report`` (dict)
        - ``roc_curve_data``: ``{fpr, tpr, thresholds}``
        - ``prediction_probabilities`` (list)
    """
    logger.info("Evaluating model: %s", model_name)
    t0 = time.time()

    # Transform if scaler is provided
    X_eval = scaler.transform(X_test) if scaler is not None else X_test

    # Predictions & probabilities
    y_pred = model.predict(X_eval)
    y_proba = (
        model.predict_proba(X_eval)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_eval)
    )

    # Core metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        logger.warning("ROC-AUC undefined (single class in y_test). Setting to 0.0.")
        auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Classification report (as dict)
    cls_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # ROC curve data
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    if len(thresholds) > 0 and np.isinf(thresholds[0]):
        thresholds[0] = float(np.max(y_proba)) + 1.0 if len(y_proba) > 0 else 2.0
    roc_data = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }

    elapsed = time.time() - t0

    logger.info(
        "%s — Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f  ROC-AUC=%.4f  (%.2f s)",
        model_name, acc, prec, rec, f1, auc, elapsed,
    )

    return {
        "model_name": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "roc_curve_data": roc_data,
        "prediction_probabilities": y_proba.tolist(),
    }


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    n_splits: int = CV_FOLDS,
) -> Dict[str, Any]:
    """Run TimeSeriesSplit cross-validation.

    ``TimeSeriesSplit`` ensures that each fold respects temporal ordering —
    the training window always precedes the validation window.

    Args:
        model: An unfitted (or cloneable) scikit-learn–compatible
            classifier.
        X: Full feature matrix (train + test combined is fine; the
            splitter handles partitioning).
        y: Full label vector.
        model_name: Human-readable model identifier.
        n_splits: Number of cross-validation folds.

    Returns:
        Dictionary with ``cv_scores`` (list), ``cv_mean`` (float),
        and ``cv_std`` (float).
    """
    logger.info("Running %d-fold TimeSeriesSplit CV for %s", n_splits, model_name)
    t0 = time.time()

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = cross_val_score(model, X, y, cv=tscv, scoring="roc_auc", error_score=0.0)

    elapsed = time.time() - t0
    logger.info(
        "%s CV — Mean AUC=%.4f ± %.4f  (%.2f s)",
        model_name,
        scores.mean(),
        scores.std(),
        elapsed,
    )

    return {
        "cv_scores": scores.tolist(),
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
    }


# ---------------------------------------------------------------------------
# Multi-model evaluation
# ---------------------------------------------------------------------------

def evaluate_all_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_full: Optional[pd.DataFrame] = None,
    y_full: Optional[pd.Series] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate all models and generate a comparison report.

    For each model the function computes hold-out metrics and,
    optionally, cross-validation scores on the full dataset.

    Args:
        models: Dictionary mapping model name to model object.
            Logistic Regression is expected as ``(model, scaler)`` tuple.
        X_test: Hold-out test feature matrix.
        y_test: Hold-out test labels.
        X_full: Optional full feature matrix for cross-validation.
        y_full: Optional full label vector for cross-validation.

    Returns:
        Dictionary mapping ``model_name`` → evaluation results dict.
    """
    logger.info("=" * 60)
    logger.info("EVALUATING ALL MODELS")
    logger.info("=" * 60)

    results: Dict[str, Dict[str, Any]] = {}

    for name, obj in models.items():
        try:
            if name == "logistic_regression":
                model, scaler = obj
                metrics = evaluate_model(model, X_test, y_test, name, scaler=scaler)
            else:
                model = obj
                metrics = evaluate_model(model, X_test, y_test, name)

            # Optional cross-validation
            if X_full is not None and y_full is not None:
                try:
                    from sklearn.base import clone

                    fresh = clone(model)
                    cv_results = cross_validate_model(
                        fresh, X_full, y_full, name
                    )
                    metrics["cross_validation"] = cv_results
                except Exception as exc:
                    logger.warning("CV failed for %s: %s", name, exc)

            results[name] = metrics

        except Exception as exc:
            logger.error("Evaluation failed for %s: %s", name, exc, exc_info=True)
            results[name] = {"model_name": name, "error": str(exc)}

    # Summary table
    logger.info("-" * 60)
    logger.info("%-25s  %8s  %8s  %8s  %8s", "Model", "Accuracy", "F1", "AUC", "Recall")
    for name, m in results.items():
        if "error" not in m:
            logger.info(
                "%-25s  %8.4f  %8.4f  %8.4f  %8.4f",
                name,
                m["accuracy"],
                m["f1"],
                m["roc_auc"],
                m["recall"],
            )
    logger.info("-" * 60)

    return results


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_evaluation_report(results: Dict[str, Any]) -> None:
    """Save evaluation results to JSON for dashboard consumption.

    Numpy types are converted to native Python types so that the
    standard ``json`` encoder can handle them.

    Args:
        results: Evaluation results dictionary produced by
            :func:`evaluate_all_models`.
    """
    report_path = REPORTS_DIR / EVALUATION_REPORT_FILE
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        """Recursively convert numpy types to Python-native types."""
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(i) for i in obj]
        return obj

    serialisable = _convert(results)

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, default=str)

    logger.info("Evaluation report saved → %s", report_path)


# ---------------------------------------------------------------------------
# Best model selection
# ---------------------------------------------------------------------------

def get_best_model(results: Dict[str, Dict[str, Any]]) -> str:
    """Determine the best model based on ROC-AUC score.

    Args:
        results: Evaluation results dictionary mapping model name to
            metrics (must contain ``roc_auc`` key).

    Returns:
        Name of the model with the highest ROC-AUC score.

    Raises:
        ValueError: If no valid evaluation results are available.
    """
    valid = {
        name: m["roc_auc"]
        for name, m in results.items()
        if "roc_auc" in m
    }
    if not valid:
        raise ValueError("No valid evaluation results to compare.")

    best_name = max(valid, key=valid.get)
    logger.info(
        "Best model: %s (ROC-AUC = %.4f)",
        best_name,
        valid[best_name],
    )
    return best_name
