"""
Bitcoin Risk Analytics — Full Pipeline
=========================================
Orchestrates the complete data-to-prediction pipeline:

1. Data Collection (market data, Fear & Greed, news sentiment, Google Trends)
2. Data Validation
3. Feature Engineering (merge + technical indicators + target label)
4. Model Training (Logistic Regression, Random Forest, XGBoost)
5. Model Evaluation (metrics, confusion matrices, ROC curves)
6. Explainability Analysis (SHAP values, feature importance)
7. Risk Score Generation (ensemble scoring, risk bands)
8. Persist all results

Usage::

    python scripts/run_pipeline.py

Environment:
    Expects the virtual-env at ``venv/`` and the project root
    one level above this script's directory.
"""

import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so ``config`` and ``src`` are importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import PROCESSED_DATA_DIR, FEATURES_DATASET_FILE, MODEL_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Individual pipeline steps
# ---------------------------------------------------------------------------

def _step_collect_data() -> None:
    """Step 1 — Collect raw data from external sources.

    Delegates to the ingestion modules.  If the raw files already
    exist on disk the collectors may short-circuit (depending on
    their implementation).
    """
    logger.info("[Step 1/8] Collecting raw data …")
    try:
        from src.ingestion import market_data, fear_greed, news_sentiment, google_trends

        market_data.collect()
        fear_greed.collect()
        news_sentiment.collect()
        google_trends.collect()
        logger.info("[Step 1/8] Data collection complete.")
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "[Step 1/8] Data collection modules not yet implemented — skipping. (%s)", exc
        )


def _step_validate_data() -> None:
    """Step 2 — Run data-quality checks on raw files."""
    logger.info("[Step 2/8] Validating data quality …")
    try:
        from src.validation import data_validator

        data_validator.validate_all()
        logger.info("[Step 2/8] Data validation complete.")
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "[Step 2/8] Validation module not yet implemented — skipping. (%s)", exc
        )


def _step_feature_engineering() -> None:
    """Step 3 — Merge raw sources and engineer features."""
    logger.info("[Step 3/8] Running feature engineering pipeline …")
    try:
        from src.features import feature_pipeline

        feature_pipeline.run()
        logger.info("[Step 3/8] Feature engineering complete.")
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "[Step 3/8] Feature pipeline not yet implemented — skipping. (%s)", exc
        )


def _step_train_models() -> dict:
    """Step 4 — Train all classifiers.

    Returns:
        Training artefacts dictionary (models, splits, feature names).
    """
    logger.info("[Step 4/8] Training models …")
    from src.modeling.trainer import run_training_pipeline

    results = run_training_pipeline()
    logger.info("[Step 4/8] Model training complete.")
    return results


def _step_evaluate_models(training_results: dict) -> dict:
    """Step 5 — Evaluate models on the hold-out test set.

    Args:
        training_results: Output from :func:`_step_train_models`.

    Returns:
        Evaluation results dictionary.
    """
    logger.info("[Step 5/8] Evaluating models …")
    import pandas as pd
    from src.modeling.evaluator import evaluate_all_models, save_evaluation_report

    models = training_results["models"]
    X_test = training_results["X_test"]
    y_test = training_results["y_test"]

    # Optionally pass full data for cross-validation
    X_full = pd.concat([training_results["X_train"], X_test])
    y_full = pd.concat([training_results["y_train"], y_test])

    eval_results = evaluate_all_models(
        models, X_test, y_test, X_full=X_full, y_full=y_full
    )
    save_evaluation_report(eval_results)
    logger.info("[Step 5/8] Model evaluation complete.")
    return eval_results


def _step_explainability(training_results: dict) -> dict:
    """Step 6 — Run SHAP explainability analysis.

    Args:
        training_results: Output from :func:`_step_train_models`.

    Returns:
        SHAP results dictionary.
    """
    logger.info("[Step 6/8] Running explainability analysis …")
    from src.explainability.shap_explainer import run_explainability_pipeline
    from src.explainability.feature_importance import (
        get_model_native_importance,
        combine_importance_rankings,
        save_feature_importance,
    )

    models = training_results["models"]
    X_test = training_results["X_test"]
    feature_names = training_results["feature_names"]

    # SHAP analysis
    shap_results = run_explainability_pipeline(models, X_test)

    # Native importance + combined rankings
    importance_data: dict = {}
    for name, obj in models.items():
        try:
            model = obj[0] if name == "logistic_regression" else obj
            native_df = get_model_native_importance(model, feature_names, name)
            native_dict = dict(zip(native_df["feature"], native_df["importance"]))

            shap_dict = shap_results.get(name, {}).get("mean_abs_shap", {})
            if shap_dict:
                combined = combine_importance_rankings(shap_dict, native_dict)
                importance_data[name] = {
                    "native": native_df,
                    "combined": combined,
                }
            else:
                importance_data[name] = {"native": native_df}
        except Exception as exc:
            logger.warning("Feature importance failed for %s: %s", name, exc)

    save_feature_importance(importance_data)
    logger.info("[Step 6/8] Explainability analysis complete.")
    return shap_results


def _step_risk_scores(training_results: dict) -> None:
    """Step 7 — Compute historical risk scores.

    Args:
        training_results: Output from :func:`_step_train_models`.
    """
    logger.info("[Step 7/8] Computing risk scores …")
    import pandas as pd
    from src.risk_engine.risk_scorer import compute_historical_risk_scores

    models = training_results["models"]

    # Use the full feature set (train + test) for historical scoring
    X_full = pd.concat([training_results["X_train"], training_results["X_test"]])

    risk_df = compute_historical_risk_scores(models, X_full)

    # Save risk scores
    output_path = PROCESSED_DATA_DIR / "risk_scores.csv"
    risk_df.to_csv(output_path, index=False)
    logger.info("[Step 7/8] Risk scores saved → %s", output_path)


def _step_save_summary(eval_results: dict, elapsed: float) -> None:
    """Step 8 — Save a final pipeline summary.

    Args:
        eval_results: Evaluation results dictionary.
        elapsed: Total pipeline wall-clock time in seconds.
    """
    logger.info("[Step 8/8] Saving pipeline summary …")
    import json

    from src.modeling.evaluator import get_best_model

    best = get_best_model(eval_results)

    summary = {
        "best_model": best,
        "best_roc_auc": eval_results[best].get("roc_auc"),
        "models_evaluated": list(eval_results.keys()),
        "total_duration_seconds": round(elapsed, 2),
    }

    summary_path = MODEL_DIR / "pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Pipeline summary saved → %s", summary_path)
    logger.info("[Step 8/8] Done.")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_full_pipeline() -> None:
    """Execute the complete analytics pipeline end-to-end.

    Steps that depend on modules not yet implemented are skipped
    gracefully so that the remaining steps can still run.

    Raises:
        Exception: Re-raises any critical error from the training,
            evaluation, or scoring steps after logging it.
    """
    logger.info("=" * 70)
    logger.info("BITCOIN RISK ANALYTICS — FULL PIPELINE")
    logger.info("=" * 70)
    t0 = time.time()

    try:
        # Steps 1–3: data collection, validation, features (may be skipped)
        _step_collect_data()
        _step_validate_data()
        _step_feature_engineering()

        # Steps 4–7: ML core (these must succeed)
        training_results = _step_train_models()
        eval_results = _step_evaluate_models(training_results)
        _step_explainability(training_results)
        _step_risk_scores(training_results)

        # Step 8: summary
        elapsed = time.time() - t0
        _step_save_summary(eval_results, elapsed)

        logger.info("=" * 70)
        logger.info(
            "PIPELINE COMPLETE — Total time: %.2f s (%.1f min)",
            elapsed,
            elapsed / 60,
        )
        logger.info("=" * 70)

    except Exception as exc:
        elapsed = time.time() - t0
        logger.error(
            "PIPELINE FAILED after %.2f s: %s", elapsed, exc, exc_info=True
        )
        raise


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_full_pipeline()
