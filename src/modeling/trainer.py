"""
Model Training Pipeline
========================
Trains Logistic Regression, Random Forest, and XGBoost classifiers
for binary risk prediction.

Design Decisions:
- Time-based train/test split (no shuffle) to prevent data leakage
- StandardScaler for Logistic Regression (tree models don't need it)
- Class weight balancing to handle imbalanced risk labels
- Models saved with joblib for fast serialization
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config.config import (
    ALL_FEATURES,
    FEATURES_DATASET_FILE,
    MODEL_DIR,
    MODEL_PARAMS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame,
                                              pd.Series, pd.Series, List[str]]:
    """Prepare features and target, split with time-based ordering.

    The last ``TEST_SIZE`` fraction of rows is held out as the test set.
    No shuffling is applied so that temporal ordering is preserved and
    future information cannot leak into the training set.

    Args:
        df: DataFrame containing feature columns and the target column.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names).

    Raises:
        ValueError: If the target column is missing or no valid features
            are found in the DataFrame.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")

    # Select only features that actually exist in the DataFrame
    available_features: List[str] = [f for f in ALL_FEATURES if f in df.columns]
    if not available_features:
        raise ValueError(
            "None of the configured ALL_FEATURES were found in the DataFrame. "
            f"Available columns: {list(df.columns)}"
        )
    logger.info(
        "Using %d / %d configured features (missing: %s)",
        len(available_features),
        len(ALL_FEATURES),
        [f for f in ALL_FEATURES if f not in df.columns] or "none",
    )

    # Subset to features + target and drop rows with NaN
    subset = df[available_features + [TARGET_COLUMN]].copy()
    rows_before = len(subset)
    subset.dropna(inplace=True)
    rows_after = len(subset)
    if rows_before != rows_after:
        logger.warning(
            "Dropped %d rows containing NaN values (%d → %d)",
            rows_before - rows_after,
            rows_before,
            rows_after,
        )

    X = subset[available_features]
    y = subset[TARGET_COLUMN].astype(int)

    # Time-based split — no shuffling
    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(
        "Train/test split: train=%d rows, test=%d rows (%.0f%% held out)",
        len(X_train),
        len(X_test),
        TEST_SIZE * 100,
    )
    logger.info("Class distribution — train: %s", dict(y_train.value_counts()))
    logger.info("Class distribution — test : %s", dict(y_test.value_counts()))

    return X_train, X_test, y_train, y_test, available_features


# ---------------------------------------------------------------------------
# Individual model trainers
# ---------------------------------------------------------------------------

def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[LogisticRegression, StandardScaler]:
    """Train Logistic Regression with StandardScaler.

    A ``StandardScaler`` is fit on ``X_train`` and applied before training
    because Logistic Regression is sensitive to feature scales.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        params: Optional hyperparameter overrides.  Defaults to
            ``MODEL_PARAMS["logistic_regression"]``.

    Returns:
        Tuple of (fitted LogisticRegression model, fitted StandardScaler).
    """
    params = params or MODEL_PARAMS["logistic_regression"]
    logger.info("Training Logistic Regression with params: %s", params)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(**params)
    t0 = time.time()
    model.fit(X_scaled, y_train)
    elapsed = time.time() - t0

    logger.info("Logistic Regression trained in %.2f s", elapsed)
    return model, scaler


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> RandomForestClassifier:
    """Train Random Forest classifier.

    Tree-based models are scale-invariant, so no scaler is applied.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        params: Optional hyperparameter overrides.  Defaults to
            ``MODEL_PARAMS["random_forest"]``.

    Returns:
        Fitted RandomForestClassifier.
    """
    params = params or MODEL_PARAMS["random_forest"]
    logger.info("Training Random Forest with params: %s", params)

    model = RandomForestClassifier(**params)
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    logger.info("Random Forest trained in %.2f s", elapsed)
    return model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> XGBClassifier:
    """Train XGBoost classifier.

    Automatically computes ``scale_pos_weight`` from the class distribution
    to counteract label imbalance.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        params: Optional hyperparameter overrides.  Defaults to
            ``MODEL_PARAMS["xgboost"]``.

    Returns:
        Fitted XGBClassifier.
    """
    params = dict(params or MODEL_PARAMS["xgboost"])  # shallow copy

    # Compute scale_pos_weight: #negative / #positive
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    if n_pos > 0:
        params.setdefault("scale_pos_weight", n_neg / n_pos)
        logger.info(
            "XGBoost scale_pos_weight set to %.3f (neg=%d, pos=%d)",
            params["scale_pos_weight"],
            n_neg,
            n_pos,
        )

    logger.info("Training XGBoost with params: %s", params)

    model = XGBClassifier(**params, use_label_encoder=False)
    t0 = time.time()
    model.fit(X_train, y_train, verbose=False)
    elapsed = time.time() - t0

    logger.info("XGBoost trained in %.2f s", elapsed)
    return model


# ---------------------------------------------------------------------------
# Composite helpers
# ---------------------------------------------------------------------------

def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Any]:
    """Train all three models and return a dictionary of model objects.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.

    Returns:
        Dictionary with keys:
        - ``"logistic_regression"``: ``(LogisticRegression, StandardScaler)``
        - ``"random_forest"``: ``RandomForestClassifier``
        - ``"xgboost"``: ``XGBClassifier``
    """
    logger.info("=" * 60)
    logger.info("TRAINING ALL MODELS")
    logger.info("=" * 60)

    t0 = time.time()
    models: Dict[str, Any] = {}

    lr_model, lr_scaler = train_logistic_regression(X_train, y_train)
    models["logistic_regression"] = (lr_model, lr_scaler)

    models["random_forest"] = train_random_forest(X_train, y_train)

    models["xgboost"] = train_xgboost(X_train, y_train)

    logger.info(
        "All models trained in %.2f s total", time.time() - t0
    )
    return models


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_models(models: Dict[str, Any], feature_names: List[str]) -> None:
    """Persist all trained models and metadata to ``MODEL_DIR``.

    Saves the following artefacts:
    - ``{name}_model.joblib`` for each model
    - ``lr_scaler.joblib`` for the Logistic Regression scaler
    - ``model_metadata.json`` with feature names and training timestamp

    Args:
        models: Dictionary produced by :func:`train_all_models`.
        feature_names: List of feature column names used for training.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name, obj in models.items():
        if name == "logistic_regression":
            model, scaler = obj
            model_path = MODEL_DIR / f"{name}_model.joblib"
            scaler_path = MODEL_DIR / "lr_scaler.joblib"
            joblib.dump(model, model_path)
            joblib.dump(scaler, scaler_path)
            logger.info("Saved %s model → %s", name, model_path)
            logger.info("Saved LR scaler   → %s", scaler_path)
        else:
            model_path = MODEL_DIR / f"{name}_model.joblib"
            joblib.dump(obj, model_path)
            logger.info("Saved %s model → %s", name, model_path)

    # Save metadata
    metadata = {
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "model_names": list(models.keys()),
        "trained_at": pd.Timestamp.now().isoformat(),
    }
    meta_path = MODEL_DIR / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("Saved model metadata → %s", meta_path)


def load_models() -> Dict[str, Any]:
    """Load all trained models from ``MODEL_DIR``.

    Returns:
        Dictionary with the same structure as :func:`train_all_models`:
        - ``"logistic_regression"``: ``(model, scaler)``
        - ``"random_forest"``: model
        - ``"xgboost"``: model

    Raises:
        FileNotFoundError: If any required model file is missing.
    """
    models: Dict[str, Any] = {}

    # Logistic Regression + scaler
    lr_path = MODEL_DIR / "logistic_regression_model.joblib"
    scaler_path = MODEL_DIR / "lr_scaler.joblib"
    if not lr_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Logistic Regression model or scaler not found at {MODEL_DIR}"
        )
    lr_model = joblib.load(lr_path)
    lr_scaler = joblib.load(scaler_path)
    models["logistic_regression"] = (lr_model, lr_scaler)
    logger.info("Loaded logistic_regression from %s", lr_path)

    # Tree-based models
    for name in ("random_forest", "xgboost"):
        model_path = MODEL_DIR / f"{name}_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"{name} model not found at {model_path}")
        models[name] = joblib.load(model_path)
        logger.info("Loaded %s from %s", name, model_path)

    return models


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_training_pipeline(
    features_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Full training pipeline: load → prepare → train → save → return.

    This is the main entry point for model training.  It reads the
    feature-engineered dataset, prepares the train/test split, trains
    all three classifiers, persists them, and returns the artefacts.

    Args:
        features_path: Path to the features CSV.  Defaults to
            ``PROCESSED_DATA_DIR / FEATURES_DATASET_FILE``.

    Returns:
        Dictionary with keys ``models``, ``X_train``, ``X_test``,
        ``y_train``, ``y_test``, and ``feature_names``.
    """
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("STARTING MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Load data -----------------------------------------------------------
    path = Path(features_path) if features_path else PROCESSED_DATA_DIR / FEATURES_DATASET_FILE
    logger.info("Loading features from %s", path)

    try:
        df = pd.read_csv(path, parse_dates=True)
    except FileNotFoundError:
        logger.error("Features file not found: %s", path)
        raise
    logger.info("Loaded dataset: %d rows × %d columns", *df.shape)

    # 2. Prepare data --------------------------------------------------------
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df)

    # 3. Train models --------------------------------------------------------
    models = train_all_models(X_train, y_train)

    # 4. Save models ---------------------------------------------------------
    save_models(models, feature_names)

    elapsed = time.time() - t0
    logger.info("Training pipeline completed in %.2f s", elapsed)

    return {
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
    }
