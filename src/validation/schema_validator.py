"""
Schema Validation — enforces expected column types and ranges
================================================================
Provides per-dataset schema definitions and a generic
:func:`validate_schema` function that checks column presence,
dtype compatibility, nullability, and value-range constraints.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ======================================================================
# Schema Definitions
# ======================================================================

MARKET_SCHEMA: dict[str, dict[str, Any]] = {
    "date": {"type": "datetime64[ns]", "nullable": False},
    "open": {"type": "float64", "min": 0},
    "high": {"type": "float64", "min": 0},
    "low": {"type": "float64", "min": 0},
    "close": {"type": "float64", "min": 0},
    "volume": {"type": "float64", "min": 0},
}

FEAR_GREED_SCHEMA: dict[str, dict[str, Any]] = {
    "date": {"type": "datetime64[ns]", "nullable": False},
    "fg_value": {"type": "int64", "min": 0, "max": 100},
    "fg_classification": {"type": "object", "nullable": False},
}

SENTIMENT_SCHEMA: dict[str, dict[str, Any]] = {
    "date": {"type": "datetime64[ns]", "nullable": False},
    "avg_daily_sentiment": {"type": "float64", "min": -1.0, "max": 1.0},
    "positive_count": {"type": "int64", "min": 0},
    "negative_count": {"type": "int64", "min": 0},
    "neutral_count": {"type": "int64", "min": 0},
    "total_articles": {"type": "int64", "min": 1},
}

TRENDS_SCHEMA: dict[str, dict[str, Any]] = {
    "date": {"type": "datetime64[ns]", "nullable": False},
    "search_bitcoin": {"type": "float64", "min": 0, "max": 100},
}


# ======================================================================
# Validation Logic
# ======================================================================


def _resolve_date_column(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, bool]:
    """Ensure ``date`` is available as a regular column for validation.

    If the DataFrame has a ``DatetimeIndex`` named ``date``, a temporary
    copy with ``date`` as a column is returned.

    Args:
        df: Input DataFrame.

    Returns:
        A tuple of ``(df_with_date_col, was_reset)``.
    """
    if isinstance(df.index, pd.DatetimeIndex) and df.index.name == "date":
        return df.reset_index(), True
    return df, False


def validate_schema(
    df: pd.DataFrame,
    schema: dict[str, dict[str, Any]],
    dataset_name: str,
) -> tuple[bool, list[str]]:
    """Validate a DataFrame against an expected schema.

    Checks performed for each column defined in *schema*:

    1. **Presence** — the column must exist.
    2. **Dtype compatibility** — the actual dtype must be compatible
       with the declared type (e.g. ``int32`` satisfies ``int64``).
    3. **Nullability** — if ``nullable`` is ``False``, the column must
       not contain any null values.
    4. **Min / Max** — numeric columns are checked against optional
       ``min`` and ``max`` bounds.

    Args:
        df: The DataFrame to validate.
        schema: A mapping of ``{column_name: {constraints}}``.
        dataset_name: Human-readable name for logging.

    Returns:
        A tuple ``(passed, errors)`` where *passed* is ``True`` when
        all constraints are satisfied and *errors* is a list of
        human-readable error strings.
    """
    logger.info("Validating schema for '%s' …", dataset_name)

    work_df, _ = _resolve_date_column(df)
    errors: list[str] = []

    for col_name, constraints in schema.items():
        # ---- 1. Presence ----
        if col_name not in work_df.columns:
            errors.append(f"Missing column: '{col_name}'")
            continue

        series = work_df[col_name]

        # ---- 2. Dtype compatibility ----
        expected_type = constraints.get("type")
        if expected_type:
            if not _dtype_compatible(series.dtype, expected_type):
                errors.append(
                    f"Column '{col_name}': expected dtype compatible with "
                    f"'{expected_type}', got '{series.dtype}'."
                )

        # ---- 3. Nullability ----
        nullable = constraints.get("nullable", True)
        if not nullable and series.isnull().any():
            n_null = int(series.isnull().sum())
            errors.append(
                f"Column '{col_name}': {n_null} null values found but "
                f"column is marked non-nullable."
            )

        # ---- 4. Min / Max bounds ----
        col_min = constraints.get("min")
        col_max = constraints.get("max")

        if col_min is not None and np.issubdtype(series.dtype, np.number):
            below = (series.dropna() < col_min).sum()
            if below > 0:
                errors.append(
                    f"Column '{col_name}': {int(below)} values below "
                    f"minimum ({col_min})."
                )

        if col_max is not None and np.issubdtype(series.dtype, np.number):
            above = (series.dropna() > col_max).sum()
            if above > 0:
                errors.append(
                    f"Column '{col_name}': {int(above)} values above "
                    f"maximum ({col_max})."
                )

    passed = len(errors) == 0

    if passed:
        logger.info("✓ Schema validation PASSED for '%s'.", dataset_name)
    else:
        logger.warning(
            "⚠ Schema validation FAILED for '%s' — %d error(s):",
            dataset_name,
            len(errors),
        )
        for err in errors:
            logger.warning("  • %s", err)

    return passed, errors


def _dtype_compatible(actual: np.dtype, expected: str) -> bool:
    """Check whether *actual* dtype is compatible with *expected*.

    Compatibility rules:
    - Exact match (after ``np.dtype`` coercion) → compatible.
    - Both are numeric sub-dtypes of the same kind → compatible.
    - ``object`` matches ``object``.
    - ``datetime64`` matches any ``datetime64[…]`` variant.

    Args:
        actual: The actual numpy dtype.
        expected: The expected dtype string from the schema.

    Returns:
        ``True`` if compatible.
    """
    try:
        expected_dtype = np.dtype(expected)
    except TypeError:
        # e.g. "object" — compare as string
        return str(actual) == expected

    # Exact match
    if actual == expected_dtype:
        return True

    # datetime64 family
    if np.issubdtype(actual, np.datetime64) and np.issubdtype(
        expected_dtype, np.datetime64
    ):
        return True

    # Numeric family (int ↔ int, float ↔ float)
    if np.issubdtype(actual, np.integer) and np.issubdtype(
        expected_dtype, np.integer
    ):
        return True

    if np.issubdtype(actual, np.floating) and np.issubdtype(
        expected_dtype, np.floating
    ):
        return True

    return False
