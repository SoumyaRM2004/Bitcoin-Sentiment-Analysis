"""
Bitcoin Risk Analytics — Flask Application
=============================================
Application factory pattern for the web dashboard.
Loads trained model artifacts at startup and serves
the executive dashboard and prediction API.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from flask import Flask

# ---------------------------------------------------------------------------
# Add project root to path so config / src imports resolve cleanly.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import (
    SECRET_KEY,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    EVALUATION_REPORT_FILE,
    SHAP_RESULTS_FILE,
    FEATURE_IMPORTANCE_FILE,
    FEATURES_DATASET_FILE,
    RISK_BANDS,
    RISK_BAND_COLORS,
    RISK_SCORE_MIN,
    RISK_SCORE_MAX,
    ALL_FEATURES,
    TARGET_COLUMN,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================================
# Application Factory
# ============================================================================

def create_app() -> Flask:
    """Create and configure the Flask application.

    Architecture Decision
    ---------------------
    * Uses the application factory pattern for testability.
    * Heavy artefacts (models, scaler, evaluation data) are loaded **once**
      at startup and stored in ``app.config`` so every request handler can
      access them without repeated disk I/O.
    """
    app = Flask(__name__)
    app.config["SECRET_KEY"] = SECRET_KEY

    # Load trained models & ancillary artefacts
    _load_models(app)

    # Register the main blueprint (page routes + API)
    from app.routes import main_bp
    app.register_blueprint(main_bp)

    logger.info("Flask application created successfully.")
    return app


# ============================================================================
# Model & Data Loading
# ============================================================================

def _safe_json_load(path: Path) -> Any:
    """Return parsed JSON from *path*, or ``None`` on any error."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None


def _safe_joblib_load(path: Path) -> Any:
    """Return joblib-deserialised object from *path*, or ``None``."""
    try:
        return joblib.load(path)
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None


def _load_models(app: Flask) -> None:
    """Load all model artefacts into ``app.config`` for reuse across requests.

    Sets ``app.config['MODELS_LOADED']`` to ``True`` only when at least one
    model file is found.  Individual keys are always populated (with ``None``
    as fallback) so downstream code can check without ``KeyError``.
    """
    logger.info("Loading model artefacts from %s …", MODEL_DIR)

    # ------------------------------------------------------------------
    # 1. Trained models
    # ------------------------------------------------------------------
    model_names = ["logistic_regression", "random_forest", "xgboost"]
    models: Dict[str, Any] = {}
    for name in model_names:
        model_path = MODEL_DIR / f"{name}_model.joblib"
        model = _safe_joblib_load(model_path)
        if model is not None:
            models[name] = model
            logger.info("  ✓ Loaded model: %s", name)

    app.config["MODELS"] = models
    app.config["MODELS_LOADED"] = len(models) > 0

    # ------------------------------------------------------------------
    # 2. Feature scaler
    # ------------------------------------------------------------------
    scaler_path = MODEL_DIR / "lr_scaler.joblib"
    app.config["SCALER"] = _safe_joblib_load(scaler_path)

    # ------------------------------------------------------------------
    # 3. Evaluation report
    # ------------------------------------------------------------------
    eval_path = REPORTS_DIR / EVALUATION_REPORT_FILE
    app.config["EVALUATION_REPORT"] = _safe_json_load(eval_path)

    # ------------------------------------------------------------------
    # 4. SHAP results
    # ------------------------------------------------------------------
    shap_path = REPORTS_DIR / SHAP_RESULTS_FILE
    app.config["SHAP_RESULTS"] = _safe_json_load(shap_path)

    # ------------------------------------------------------------------
    # 5. Feature importance
    # ------------------------------------------------------------------
    fi_path = REPORTS_DIR / FEATURE_IMPORTANCE_FILE
    app.config["FEATURE_IMPORTANCE"] = _safe_json_load(fi_path)

    # ------------------------------------------------------------------
    # 6. Historical / features dataset (for dashboard charts)
    # ------------------------------------------------------------------
    features_file = PROCESSED_DATA_DIR / FEATURES_DATASET_FILE
    try:
        df = pd.read_csv(features_file, parse_dates=["date"])
        app.config["FEATURES_DF"] = df
        logger.info("  ✓ Loaded features dataset: %d rows", len(df))
    except Exception as exc:
        logger.warning("Could not load features dataset: %s", exc)
        app.config["FEATURES_DF"] = None

    # ------------------------------------------------------------------
    # 7. Risk configuration (convenient references for routes)
    # ------------------------------------------------------------------
    app.config["RISK_BANDS"] = RISK_BANDS
    app.config["RISK_BAND_COLORS"] = RISK_BAND_COLORS
    app.config["RISK_SCORE_MIN"] = RISK_SCORE_MIN
    app.config["RISK_SCORE_MAX"] = RISK_SCORE_MAX
    app.config["ALL_FEATURES"] = ALL_FEATURES
    app.config["TARGET_COLUMN"] = TARGET_COLUMN

    if app.config["MODELS_LOADED"]:
        logger.info("Model loading complete — %d model(s) available.", len(models))
    else:
        logger.warning(
            "No trained models found in %s. "
            "The dashboard will run in demo mode with synthetic data.",
            MODEL_DIR,
        )
